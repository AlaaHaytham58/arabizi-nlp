"""Multi-model Ensemble Beam Search, L2R+R2L Bidirectional Reranking, and CER-MBR Decoding.

Student C deliverable on branch `arabizinet-2026`.

Supports 3 modes:
  1) Step-by-step log-probability averaged Ensemble Beam Search across ANY mix of our 6
     architectures (vanilla, modern, frontier, mhc, diff_conformer, arabizinet).
  2) Bidirectional L2R + R2L candidate pooling, teacher-forced cross-model rescoring,
     and Minimum Bayes Risk (MBR) decoding directly minimizing expected CER.
  3) Instant text-only CER-MBR consensus over existing `dev_preds_*.csv` files.

Examples (run from `arabizi-nlp/` repo root):
  # A) Instant 3-model CER-MBR consensus on existing 50k bake-off prediction CSVs:
  python -X utf8 src/ensemble_decode.py \
      --pred-files results/dev_preds_bakeoff_50k_mhc.csv \
                   results/dev_preds_bakeoff_50k_diff_conformer_ctc.csv \
                   results/dev_preds_bakeoff_50k_frontier.csv \
      --weights 1.2 1.0 1.0 \
      --run-name ensemble_50k_3model_mbr

  # B) True step-by-step Ensemble Beam Search + CER-MBR over trained checkpoints:
  python -X utf8 src/ensemble_decode.py \
      --checkpoints models/arabizinet_full_512_l2r_best.pt models/char_transformer_full_modern_512_best.pt \
      --weights 1.3 1.0 --beam-size 5 --mbr \
      --val data/val_clean.csv --val-raw data/val.csv \
      --run-name ensemble_full_arabizinet_modern_beam5_mbr

  # C) Full L2R + R2L bidirectional reranking + CER-MBR:
  python -X utf8 src/ensemble_decode.py \
      --checkpoints models/arabizinet_full_512_l2r_best.pt models/char_transformer_full_modern_512_best.pt \
      --r2l-checkpoints models/arabizinet_full_512_r2l_best.pt \
      --weights 1.2 1.0 --r2l-weights 1.0 --beam-size 5 --mbr \
      --val data/val_clean.csv --val-raw data/val.csv \
      --run-name ensemble_full_l2r_r2l_mbr
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import json
import math
from pathlib import Path
import time
from typing import Sequence

import pandas as pd
import torch
import torch.nn.functional as F

try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein

    def _edit_distance(a: str, b: str) -> int:
        return int(_RFLevenshtein.distance(a, b))
except ImportError:
    try:
        from metrics import edit_distance as _edit_distance
    except ImportError:
        from src.metrics import edit_distance as _edit_distance

try:
    from char_transformer import (
        BOS_ID,
        EOS_ID,
        PAD_ID,
        CharTransformer,
        CharVocab,
        apply_repetition_guard,
        beam_search_nbest,
        is_already_arabic,
        load_checkpoint,
        score_target_sequences,
        split_long_franco,
    )
    from clean import clean_franco_input, fix_spaces
    from metrics import ENGINE as METRICS_ENGINE, score
except ImportError:
    from src.char_transformer import (
        BOS_ID,
        EOS_ID,
        PAD_ID,
        CharTransformer,
        CharVocab,
        apply_repetition_guard,
        beam_search_nbest,
        is_already_arabic,
        load_checkpoint,
        score_target_sequences,
        split_long_franco,
    )
    from src.clean import clean_franco_input, fix_spaces
    from src.metrics import ENGINE as METRICS_ENGINE, score


def _default_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native_bf16 else torch.float16


def select_mbr_cer(candidates: Sequence[str], weights: Sequence[float]) -> str:
    """Select the candidate minimizing expected Character Error Rate (CER-MBR).

    Merges duplicate candidates (summing their posterior weights) and breaks ties
    in favor of the highest posterior weight.
    """
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]

    # Deduplicate while preserving insertion order and summing weights
    agg: dict[str, float] = {}
    for c, w in zip(candidates, weights):
        agg[c] = agg.get(c, 0.0) + float(w)

    unique_cands = list(agg.keys())
    unique_weights = [agg[c] for c in unique_cands]
    if len(unique_cands) == 1:
        return unique_cands[0]

    total_w = sum(unique_weights)
    if total_w <= 0.0:
        probs = [1.0 / len(unique_cands)] * len(unique_cands)
    else:
        probs = [w / total_w for w in unique_weights]

    # Precompute reference denominators max(1, len(ref))
    ref_lens = [max(1, len(r)) for r in unique_cands]
    n = len(unique_cands)

    # Precompute symmetric pairwise edit distance matrix once
    dist = [[0] * n for _ in range(n)]
    for i in range(n):
        ci = unique_cands[i]
        for j in range(i + 1, n):
            d = _edit_distance(ci, unique_cands[j])
            dist[i][j] = d
            dist[j][i] = d

    best_idx = 0
    best_risk = float("inf")
    best_prob = -1.0
    for i in range(n):
        risk = 0.0
        for j in range(n):
            if i != j:
                risk += probs[j] * (dist[i][j] / ref_lens[j])
        if risk < best_risk - 1e-12 or (abs(risk - best_risk) <= 1e-12 and probs[i] > best_prob):
            best_risk = risk
            best_prob = probs[i]
            best_idx = i

    return unique_cands[best_idx]


def _scores_to_probs(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not scores:
        return []
    temp = max(1e-4, float(temperature))
    scaled = [float(s) / temp for s in scores]
    m = max(scaled)
    exps = [math.exp(max(-60.0, s - m)) for s in scaled]
    z = sum(exps)
    return [e / z for e in exps] if z > 0 else [1.0 / len(scores)] * len(scores)


def _expand_kv(kv_list: list, bsz: int, beam_size: int) -> list:
    expanded = []
    for k, v in kv_list:
        k_exp = (
            k.unsqueeze(1)
            .expand(bsz, beam_size, -1, -1, -1)
            .reshape(bsz * beam_size, k.size(1), k.size(2), k.size(3))
        )
        v_exp = (
            v.unsqueeze(1)
            .expand(bsz, beam_size, -1, -1, -1)
            .reshape(bsz * beam_size, v.size(1), v.size(2), v.size(3))
        )
        expanded.append((k_exp.contiguous(), v_exp.contiguous()))
    return expanded


def _expand_convs(conv_list: list | None, bsz: int, beam_size: int) -> list | None:
    if conv_list is None:
        return None
    expanded = []
    for item in conv_list:
        if item is None:
            expanded.append(None)
        else:
            c1, c2 = item
            e1 = (
                c1.unsqueeze(1)
                .expand(bsz, beam_size, -1, -1)
                .reshape(bsz * beam_size, c1.size(1), c1.size(2))
                .contiguous()
                if c1 is not None
                else None
            )
            e2 = (
                c2.unsqueeze(1)
                .expand(bsz, beam_size, -1, -1)
                .reshape(bsz * beam_size, c2.size(1), c2.size(2))
                .contiguous()
                if c2 is not None
                else None
            )
            expanded.append((e1, e2))
    return expanded


def _reorder_kv(kv_list: list, reorder_idx: torch.Tensor) -> list:
    return [(k.index_select(0, reorder_idx), v.index_select(0, reorder_idx)) for k, v in kv_list]


def _reorder_convs(conv_list: list | None, reorder_idx: torch.Tensor) -> list | None:
    if conv_list is None:
        return None
    out = []
    for item in conv_list:
        if item is None:
            out.append(None)
        else:
            out.append(
                (
                    item[0].index_select(0, reorder_idx) if item[0] is not None else None,
                    item[1].index_select(0, reorder_idx) if item[1] is not None else None,
                )
            )
    return out


@torch.inference_mode()
def ensemble_beam_search_nbest(
    models: Sequence[CharTransformer],
    src_tensors: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    beam_size: int = 5,
    length_penalty: float = 0.6,
    max_new_tokens: int | None = None,
    length_ratio_cap: float = 1.6,
    min_extra_tokens: int = 24,
    amp_dtype: torch.dtype | None = None,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
) -> tuple[list[list[list[int]]], list[list[float]]]:
    """True step-by-step log-prob averaged ensemble beam search across any mix of our 6 archs.

    All models must share the same target vocabulary (and target direction). Each model can
    have its own source tensor / vocabulary and its own architecture (e.g., arabizinet + modern).
    """
    n_models = len(models)
    assert n_models >= 1 and len(src_tensors) == n_models
    if n_models == 1:
        return beam_search_nbest(
            models[0],
            src_tensors[0],
            beam_size=beam_size,
            length_penalty=length_penalty,
            max_new_tokens=max_new_tokens,
            length_ratio_cap=length_ratio_cap,
            min_extra_tokens=min_extra_tokens,
            amp_dtype=amp_dtype,
            max_repeat_char=max_repeat_char,
            no_repeat_ngram=no_repeat_ngram,
        )

    w_raw = [1.0] * n_models if weights is None else [float(w) for w in weights]
    w_sum = sum(w_raw)
    norm_w = [w / w_sum for w in w_raw]

    device = src_tensors[0].device
    bsz = src_tensors[0].size(0)
    max_src_len = max(t.size(1) for t in src_tensors)
    vocab_size = models[0].lm_head.out_features
    for m in models[1:]:
        if m.lm_head.out_features != vocab_size:
            raise ValueError("Step-by-step ensemble requires identical target vocabulary size across models.")

    if max_new_tokens is None:
        max_new_tokens = min(1024, int(max_src_len * length_ratio_cap) + min_extra_tokens)

    use_amp = amp_dtype is not None and device.type == "cuda"
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()

    with amp_ctx:
        memories = []
        src_keep_masks = []
        src_keep_masks_exp = []
        for m, st in zip(models, src_tensors):
            mem, skm = m.encode(st)
            memories.append(mem)
            src_keep_masks.append(skm)
            src_keep_masks_exp.append(
                skm.unsqueeze(1)
                .expand(bsz, beam_size, 1, 1, st.size(1))
                .reshape(bsz * beam_size, 1, 1, st.size(1))
            )

        bos = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
        avg_log_probs0 = torch.zeros((bsz, vocab_size), dtype=torch.float32, device=device)
        past_self_kvs = []
        past_cross_kvs = []
        past_convs = []

        for m, mem, skm, w in zip(models, memories, src_keep_masks, norm_w):
            logits0, skv0, ckv0, conv0 = m.decode(
                bos, memory=mem, src_keep_mask=skm, use_cache=True, pos_offset=0
            )
            avg_log_probs0 = avg_log_probs0 + w * F.log_softmax(logits0[:, -1, :].float(), dim=-1)
            past_self_kvs.append(_expand_kv(skv0, bsz, beam_size))
            past_cross_kvs.append(_expand_kv(ckv0, bsz, beam_size))
            past_convs.append(_expand_convs(conv0, bsz, beam_size))

        avg_log_probs0[:, PAD_ID] = -1e9
        avg_log_probs0[:, BOS_ID] = -1e9

        topk_scores, topk_tokens = avg_log_probs0.topk(beam_size, dim=-1)
        beam_scores = topk_scores
        sequences = topk_tokens.unsqueeze(-1)
        finished = topk_tokens == EOS_ID
        lengths = torch.ones((bsz, beam_size), dtype=torch.float32, device=device)
        next_token = topk_tokens.reshape(bsz * beam_size, 1)
        batch_offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)

        for step in range(1, max_new_tokens):
            if bool(finished.all()):
                break

            avg_log_probs = torch.zeros((bsz * beam_size, vocab_size), dtype=torch.float32, device=device)
            for idx_m, (m, w) in enumerate(zip(models, norm_w)):
                logits, n_skv, n_ckv, n_conv = m.decode(
                    next_token,
                    memory=None,
                    src_keep_mask=src_keep_masks_exp[idx_m],
                    past_self_kvs=past_self_kvs[idx_m],
                    past_cross_kvs=past_cross_kvs[idx_m],
                    past_convs=past_convs[idx_m],
                    use_cache=True,
                    pos_offset=step,
                )
                past_self_kvs[idx_m] = n_skv
                past_cross_kvs[idx_m] = n_ckv
                past_convs[idx_m] = n_conv
                avg_log_probs = avg_log_probs + w * F.log_softmax(logits[:, -1, :].float(), dim=-1)

            log_probs = avg_log_probs.view(bsz, beam_size, vocab_size)
            log_probs[:, :, PAD_ID] = -1e9
            log_probs[:, :, BOS_ID] = -1e9
            if max_repeat_char > 0 or no_repeat_ngram > 1:
                log_probs = apply_repetition_guard(
                    log_probs,
                    sequences,
                    max_repeat_char=max_repeat_char,
                    no_repeat_ngram=no_repeat_ngram,
                )

            if bool(finished.any()):
                fin_mask = finished.unsqueeze(-1)
                fin_lp = torch.full_like(log_probs, -1e9)
                fin_lp[:, :, PAD_ID] = 0.0
                log_probs = torch.where(fin_mask, fin_lp, log_probs)

            cand_scores = beam_scores.unsqueeze(-1) + log_probs
            cand_lengths = lengths.unsqueeze(-1) + (~finished).float().unsqueeze(-1)
            norm_scores = cand_scores / (cand_lengths.clamp(min=1.0) ** length_penalty)

            flat_norm = norm_scores.view(bsz, beam_size * vocab_size)
            _, best_flat_idx = flat_norm.topk(beam_size, dim=-1)

            parent_beam = best_flat_idx // vocab_size
            chosen_token = best_flat_idx % vocab_size

            flat_raw = cand_scores.view(bsz, beam_size * vocab_size)
            beam_scores = flat_raw.gather(1, best_flat_idx)
            prev_finished = finished.gather(1, parent_beam)
            lengths = lengths.gather(1, parent_beam) + (~prev_finished).float()
            finished = prev_finished | (chosen_token == EOS_ID)

            gather_seq_idx = parent_beam.unsqueeze(-1).expand(-1, -1, sequences.size(-1))
            sequences = torch.cat([sequences.gather(1, gather_seq_idx), chosen_token.unsqueeze(-1)], dim=-1)

            reorder_idx = (batch_offsets + parent_beam).reshape(-1)
            for idx_m in range(n_models):
                past_self_kvs[idx_m] = _reorder_kv(past_self_kvs[idx_m], reorder_idx)
                past_convs[idx_m] = _reorder_convs(past_convs[idx_m], reorder_idx)

            next_token = torch.where(finished, torch.full_like(chosen_token, EOS_ID), chosen_token)
            next_token = next_token.reshape(bsz * beam_size, 1)

        final_norm_scores = beam_scores / (lengths.clamp(min=1.0) ** length_penalty)
        order = final_norm_scores.argsort(dim=-1, descending=True)
        sorted_scores = final_norm_scores.gather(1, order)
        sorted_seqs = sequences.gather(1, order.unsqueeze(-1).expand(-1, -1, sequences.size(-1)))

    return sorted_seqs.cpu().tolist(), sorted_scores.cpu().tolist()


def _encode_batch(vocab: CharVocab, texts: Sequence[str], device: torch.device) -> torch.Tensor:
    encoded = [vocab.encode(t, add_eos=True) for t in texts]
    max_len = max(len(seq) for seq in encoded)
    tensor = torch.full((len(encoded), max_len), PAD_ID, dtype=torch.long, device=device)
    for i, seq in enumerate(encoded):
        tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return tensor


@torch.inference_mode()
def translate_ensemble(
    l2r_bundle: Sequence[tuple[CharTransformer, CharVocab, CharVocab, float]],
    franco_sentences: Sequence[str],
    r2l_bundle: Sequence[tuple[CharTransformer, CharVocab, CharVocab, float]] = (),
    beam_size: int = 5,
    length_penalty: float = 0.6,
    batch_size: int = 128,
    max_chunk_chars: int = 550,
    apply_clean: bool = True,
    pass_through_arabic: bool = True,
    preserve_newlines: bool = True,
    use_mbr: bool = True,
    mbr_temperature: float = 0.05,
    show_progress: bool = True,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    max_repeat_char: int = 10,
    no_repeat_ngram: int = 20,
    save_candidates_path: str | Path | None = None,
    model_names: Sequence[str] | None = None,
) -> list[str]:
    """Full end-to-end ensemble translation with multi-line preservation, L2R+R2L reranking, and CER-MBR."""
    if not franco_sentences:
        return []
    if not l2r_bundle and not r2l_bundle:
        raise ValueError("Provide at least one L2R or R2L model bundle.")

    all_bundle = list(l2r_bundle) + list(r2l_bundle)
    for m, _, _, _ in all_bundle:
        m.eval()
    if device is None:
        device = next(all_bundle[0][0].parameters()).device
    if amp_dtype is None:
        amp_dtype = _default_amp_dtype(device)

    # 1) Plan multi-line documents -> flat chunk list
    chunks: list[str] = []
    doc_plans: list[list[tuple[str, int, int] | tuple[str, str]]] = []
    passthrough_count = 0

    for raw in franco_sentences:
        raw_str = "" if raw is None else str(raw)
        lines = raw_str.split("\n") if (preserve_newlines and "\n" in raw_str) else [raw_str]
        line_plan: list[tuple[str, int, int] | tuple[str, str]] = []
        for line in lines:
            if not line.strip():
                line_plan.append(("empty", ""))
                continue
            if pass_through_arabic and is_already_arabic(line):
                line_plan.append(("passthrough", fix_spaces(line)))
                passthrough_count += 1
                continue
            text = clean_franco_input(line) if apply_clean else line
            if not text:
                line_plan.append(("empty", ""))
                continue
            pieces = split_long_franco(text, max_chars=max_chunk_chars)
            start = len(chunks)
            chunks.extend(pieces)
            line_plan.append(("chunks", start, len(chunks)))
        doc_plans.append(line_plan)

    if not chunks:
        return [
            "\n".join(item[1] if item[0] == "passthrough" else "" for item in lp)
            for lp in doc_plans
        ]

    # Check if L2R models share a target vocabulary for step-by-step decoding
    l2r_shared_vocab = (
        len(l2r_bundle) > 0 and all(b[2].itos == l2r_bundle[0][2].itos for b in l2r_bundle)
    )
    r2l_shared_vocab = (
        len(r2l_bundle) > 0 and all(b[2].itos == r2l_bundle[0][2].itos for b in r2l_bundle)
    )
    need_cross_rescore = (len(r2l_bundle) > 0) or (len(l2r_bundle) > 1 and not l2r_shared_vocab)

    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    total_chunks = len(order)
    chunk_cands: list[list[str]] = [[] for _ in range(total_chunks)]
    chunk_scores: list[list[float]] = [[] for _ in range(total_chunks)]

    report_step = max(batch_size, total_chunks // 5) if (show_progress and total_chunks >= 500) else 0
    next_report = report_step
    t0 = time.time()

    # 2) Generate N-best candidates per chunk
    for start in range(0, total_chunks, batch_size):
        batch_indices = order[start : start + batch_size]
        batch_texts = [chunks[i] for i in batch_indices]

        if l2r_bundle:
            if l2r_shared_vocab:
                l2r_models = [b[0] for b in l2r_bundle]
                l2r_srcs = [_encode_batch(b[1], batch_texts, device) for b in l2r_bundle]
                l2r_weights = [b[3] for b in l2r_bundle]
                tv = l2r_bundle[0][2]
                nbest_ids, nbest_sc = ensemble_beam_search_nbest(
                    l2r_models,
                    l2r_srcs,
                    weights=l2r_weights,
                    beam_size=beam_size,
                    length_penalty=length_penalty,
                    amp_dtype=amp_dtype,
                    max_repeat_char=max_repeat_char,
                    no_repeat_ngram=no_repeat_ngram,
                )
                for idx, beams, scs in zip(batch_indices, nbest_ids, nbest_sc):
                    for seq, sc in zip(beams, scs):
                        chunk_cands[idx].append(tv.decode(seq))
                        chunk_scores[idx].append(sc)
            else:
                for m, sv, tv, _ in l2r_bundle:
                    st = _encode_batch(sv, batch_texts, device)
                    nbest_ids, nbest_sc = beam_search_nbest(
                        m,
                        st,
                        beam_size=beam_size,
                        length_penalty=length_penalty,
                        amp_dtype=amp_dtype,
                        max_repeat_char=max_repeat_char,
                        no_repeat_ngram=no_repeat_ngram,
                    )
                    for idx, beams, scs in zip(batch_indices, nbest_ids, nbest_sc):
                        for seq, sc in zip(beams, scs):
                            chunk_cands[idx].append(tv.decode(seq))
                            chunk_scores[idx].append(sc)

        if r2l_bundle:
            if r2l_shared_vocab:
                r2l_models = [b[0] for b in r2l_bundle]
                r2l_srcs = [_encode_batch(b[1], batch_texts, device) for b in r2l_bundle]
                r2l_weights = [b[3] for b in r2l_bundle]
                tv = r2l_bundle[0][2]
                nbest_ids, nbest_sc = ensemble_beam_search_nbest(
                    r2l_models,
                    r2l_srcs,
                    weights=r2l_weights,
                    beam_size=beam_size,
                    length_penalty=length_penalty,
                    amp_dtype=amp_dtype,
                    max_repeat_char=max_repeat_char,
                    no_repeat_ngram=no_repeat_ngram,
                )
                for idx, beams, scs in zip(batch_indices, nbest_ids, nbest_sc):
                    for seq, sc in zip(beams, scs):
                        chunk_cands[idx].append(tv.decode(seq)[::-1])
                        chunk_scores[idx].append(sc)
            else:
                for m, sv, tv, _ in r2l_bundle:
                    st = _encode_batch(sv, batch_texts, device)
                    nbest_ids, nbest_sc = beam_search_nbest(
                        m,
                        st,
                        beam_size=beam_size,
                        length_penalty=length_penalty,
                        amp_dtype=amp_dtype,
                        max_repeat_char=max_repeat_char,
                        no_repeat_ngram=no_repeat_ngram,
                    )
                    for idx, beams, scs in zip(batch_indices, nbest_ids, nbest_sc):
                        for seq, sc in zip(beams, scs):
                            chunk_cands[idx].append(tv.decode(seq)[::-1])
                            chunk_scores[idx].append(sc)

        done = min(start + batch_size, total_chunks)
        if report_step and done >= next_report:
            pct = 100.0 * done / total_chunks
            print(
                f"  [ensemble beam={beam_size}] {pct:5.1f}% ({done:,}/{total_chunks:,} chunks) "
                f"| {time.time() - t0:.1f}s",
                flush=True,
            )
            next_report += report_step

    # 3) Cross-model rescoring (when R2L or disjoint vocabs are present)
    chunk_preds = [""] * total_chunks
    if need_cross_rescore:
        t_rs = time.time()
        pair_src: list[str] = []
        pair_tgt: list[str] = []
        chunk_spans: list[tuple[int, int]] = []

        for idx in range(total_chunks):
            seen: dict[str, None] = {}
            for c in chunk_cands[idx]:
                if c not in seen:
                    seen[c] = None
            uniq = list(seen.keys()) or [""]
            s = len(pair_src)
            for c in uniq:
                pair_src.append(chunks[idx])
                pair_tgt.append(c)
            chunk_spans.append((s, len(pair_src)))

        total_w = sum(b[3] for b in all_bundle)
        combined = [0.0] * len(pair_src)
        per_model_scores: list[list[float]] = []
        for m, sv, tv, w in all_bundle:
            w_norm = float(w) / total_w
            m_scores = score_target_sequences(
                m,
                sv,
                tv,
                pair_src,
                pair_tgt,
                length_penalty=length_penalty,
                batch_size=max(batch_size, 128),
                amp_dtype=amp_dtype,
            )
            if save_candidates_path is not None:
                per_model_scores.append([round(float(x), 5) for x in m_scores])
            for k, sc in enumerate(m_scores):
                combined[k] += w_norm * sc

        if save_candidates_path is not None:
            cand_out = Path(save_candidates_path)
            cand_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "model_names": list(model_names) if model_names else [f"m{i}" for i in range(len(all_bundle))],
                "doc_plans": doc_plans,
                "chunk_spans": chunk_spans,
                "pair_tgt": pair_tgt,
                "per_model_scores": per_model_scores,
            }
            with gzip.open(cand_out, "wt", encoding="utf-8") as gz:
                json.dump(payload, gz, ensure_ascii=False)
            print(f"  [saved] candidate pool ({len(pair_tgt):,} cands) -> {cand_out}", flush=True)

        if show_progress and total_chunks >= 500:
            print(
                f"  [rescore] scored {len(pair_src):,} candidates across {len(all_bundle)} model(s) "
                f"in {time.time() - t_rs:.1f}s",
                flush=True,
            )

        trunc_rescued = 0
        for idx, (s, e) in enumerate(chunk_spans):
            cands = pair_tgt[s:e]
            scs = combined[s:e]
            if use_mbr and len(cands) > 1:
                probs = _scores_to_probs(scs, temperature=mbr_temperature)
                chosen = select_mbr_cer(cands, probs)
            else:
                best_i = max(range(len(scs)), key=lambda j: scs[j])
                chosen = cands[best_i]

            # Conservative truncation guard: if a long chunk (>=40 chars) suffered a
            # catastrophic early-<eos> truncation (<35% of source len), rescue it
            # with the highest-scoring non-truncated candidate from the ensemble pool.
            src_len = len(chunks[idx])
            if src_len >= 40 and len(chosen) < int(0.35 * src_len):
                healthy = [j for j, c in enumerate(cands) if len(c) >= int(0.45 * src_len)]
                if healthy:
                    best_h = max(healthy, key=lambda j: scs[j])
                    chosen = cands[best_h]
                    trunc_rescued += 1

            chunk_preds[idx] = chosen
        if show_progress and trunc_rescued > 0:
            print(f"  [trunc-guard] rescued {trunc_rescued:,} truncated chunk(s) from ensemble pool", flush=True)
    else:
        for idx in range(total_chunks):
            cands = chunk_cands[idx]
            scs = chunk_scores[idx]
            if not cands:
                chunk_preds[idx] = ""
            elif use_mbr and len(cands) > 1:
                probs = _scores_to_probs(scs, temperature=mbr_temperature)
                chunk_preds[idx] = select_mbr_cer(cands, probs)
            else:
                chunk_preds[idx] = cands[0]

    if show_progress and passthrough_count > 0 and total_chunks >= 500:
        print(f"  [ensemble] passed through {passthrough_count:,} already-Arabic line(s) verbatim", flush=True)

    # 4) Reassemble multi-line documents
    outputs: list[str] = []
    for lp in doc_plans:
        out_lines = []
        for item in lp:
            if item[0] == "passthrough":
                out_lines.append(item[1])
            elif item[0] == "empty":
                out_lines.append("")
            else:
                _, s, e = item
                out_lines.append(" ".join(chunk_preds[s:e]).strip())
        outputs.append("\n".join(out_lines))
    return outputs


def ensemble_prediction_csvs(
    pred_files: Sequence[str | Path],
    weights: Sequence[float] | None = None,
) -> tuple[list[str], list[str] | None, list[str]]:
    """Run text-only weighted CER-MBR consensus over saved `dev_preds_*.csv` files."""
    if not pred_files:
        raise ValueError("Provide at least one prediction CSV file.")
    dfs = [pd.read_csv(p, keep_default_na=False) for p in pred_files]
    n = len(dfs[0])
    for p, df in zip(pred_files[1:], dfs[1:]):
        if len(df) != n:
            raise ValueError(f"Row count mismatch: {pred_files[0]} has {n}, {p} has {len(df)}")

    w = [1.0] * len(dfs) if weights is None else [float(x) for x in weights]
    if len(w) != len(dfs):
        raise ValueError(f"Got {len(w)} weights for {len(dfs)} prediction files.")

    franco = dfs[0]["Franco"].tolist() if "Franco" in dfs[0].columns else [""] * n
    gold = dfs[0]["gold"].tolist() if "gold" in dfs[0].columns else None
    pred_cols = [df["pred"].tolist() for df in dfs]

    consensus: list[str] = []
    for i in range(n):
        cands = [col[i] for col in pred_cols]
        consensus.append(select_mbr_cer(cands, w))
    return franco, gold, consensus


def rerank_saved_candidates(
    cand_path: str | Path,
    weights: Sequence[float] | None = None,
    use_mbr: bool = True,
    mbr_temperature: float = 0.05,
) -> tuple[list[str], list[str]]:
    """Re-select outputs from a saved `.json.gz` candidate pool in seconds (no GPU needed)."""
    with gzip.open(cand_path, "rt", encoding="utf-8") as gz:
        payload = json.load(gz)

    model_names: list[str] = payload["model_names"]
    doc_plans = payload["doc_plans"]
    chunk_spans = payload["chunk_spans"]
    pair_tgt: list[str] = payload["pair_tgt"]
    per_model_scores: list[list[float]] = payload["per_model_scores"]
    n_models = len(per_model_scores)

    w = [1.0] * n_models if weights is None else [float(x) for x in weights]
    if len(w) != n_models:
        raise ValueError(f"Got {len(w)} weights for {n_models} saved models ({model_names}).")
    total_w = sum(w)
    w_norm = [x / total_w for x in w]

    n_pairs = len(pair_tgt)
    combined = [0.0] * n_pairs
    for m_idx, scores in enumerate(per_model_scores):
        wm = w_norm[m_idx]
        if wm == 0.0:
            continue
        for k, sc in enumerate(scores):
            combined[k] += wm * sc

    chunk_preds = [""] * len(chunk_spans)
    for idx, (s, e) in enumerate(chunk_spans):
        cands = pair_tgt[s:e]
        scs = combined[s:e]
        if use_mbr and len(cands) > 1:
            probs = _scores_to_probs(scs, temperature=mbr_temperature)
            chunk_preds[idx] = select_mbr_cer(cands, probs)
        else:
            best_i = max(range(len(scs)), key=lambda j: scs[j])
            chunk_preds[idx] = cands[best_i]

    outputs: list[str] = []
    for lp in doc_plans:
        out_lines = []
        for item in lp:
            if item[0] == "passthrough":
                out_lines.append(item[1])
            elif item[0] == "empty":
                out_lines.append("")
            else:
                _, s, e = item
                out_lines.append(" ".join(chunk_preds[s:e]).strip())
        outputs.append("\n".join(out_lines))
    return outputs, model_names


def _load_val_sample(val_path: Path, sample_size: int = 20000, seed: int = 42) -> tuple[list[str], list[str]]:
    df = pd.read_csv(val_path, usecols=["franco", "egyptian"], keep_default_na=False)
    if sample_size > 0 and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    return df["franco"].tolist(), df["egyptian"].tolist()


def _log_experiment(model_name: str, notes: str, res: dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [{"model": model_name, "notes": notes, **{k: round(v, 4) for k, v in res.items()}}]
    )
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-model Ensemble Beam Search, L2R+R2L Reranking, and CER-MBR.")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="L2R checkpoint .pt paths.")
    ap.add_argument("--r2l-checkpoints", nargs="*", default=[], help="R2L (reverse_target=True) checkpoint .pt paths.")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Weights for L2R checkpoints / pred-files.")
    ap.add_argument("--r2l-weights", nargs="*", type=float, default=None, help="Weights for R2L checkpoints.")
    ap.add_argument(
        "--pred-files",
        nargs="*",
        default=[],
        help="Text-only CER-MBR mode: pass existing dev_preds_*.csv files instead of checkpoints.",
    )

    ap.add_argument("--val", type=str, default="data/val_clean.csv")
    ap.add_argument("--val-raw", type=str, default="", help="Optional raw val.csv for test-day evaluation.")
    ap.add_argument("--val-size", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--apply-clean", action="store_true", help="Apply clean_franco_input on --val.")

    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--max-repeat-char", type=int, default=10, help="Cap identical consecutive chars (0 = off).")
    ap.add_argument("--no-repeat-ngram", type=int, default=20, help="Block 3rd repeat of N-char phrase (0 = off).")
    ap.add_argument("--mbr", action="store_true", help="Enable CER-Utility Minimum Bayes Risk selection.")
    ap.add_argument(
        "--mbr-temp",
        type=float,
        default=0.05,
        help="Softmax temperature for MBR posterior over length-normalized scores (default 0.05).",
    )
    ap.add_argument(
        "--save-candidates",
        type=str,
        default="",
        help="Optional .json.gz path to save rescored candidate pool for instant weight/temp sweeps.",
    )
    ap.add_argument(
        "--from-candidates",
        type=str,
        default="",
        help="Load a saved .json.gz candidate pool and instantly re-rank on CPU (no GPU needed).",
    )
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--run-name", type=str, default="ensemble_eval")
    ap.add_argument("--results-dir", type=str, default="results")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.pred_files:
        t0 = time.time()
        franco, gold, preds = ensemble_prediction_csvs(args.pred_files, weights=args.weights)
        elapsed = time.time() - t0
        out_csv = results_dir / f"dev_preds_{args.run_name}.csv"
        if gold is not None:
            res = score(preds, gold)
            print(
                f"[csv-mbr {args.run_name}] ({elapsed:.1f}s, {len(args.pred_files)} files, metrics={METRICS_ENGINE}) "
                f"CER={res['CER'] * 100:.2f}% | WER={res['WER'] * 100:.2f}% | EXACT={res['EXACT'] * 100:.2f}%"
            )
            pd.DataFrame({"Franco": franco, "gold": gold, "pred": preds}).to_csv(
                out_csv, index=False, encoding="utf-8"
            )
            notes = f"csv_mbr files={[Path(p).name for p in args.pred_files]}, w={args.weights}"
            _log_experiment(args.run_name, notes, res, results_dir / "experiments.csv")
            print(f"[saved] {out_csv} | logged -> {results_dir / 'experiments.csv'}")
        else:
            pd.DataFrame({"Franco": franco, "pred": preds}).to_csv(out_csv, index=False, encoding="utf-8")
            print(f"[csv-mbr] saved {len(preds):,} consensus predictions -> {out_csv} ({elapsed:.1f}s)")
        return

    if args.from_candidates:
        t0 = time.time()
        val_franco, val_gold = _load_val_sample(Path(args.val), sample_size=args.val_size, seed=args.seed)
        preds, m_names = rerank_saved_candidates(
            args.from_candidates,
            weights=args.weights,
            use_mbr=args.mbr,
            mbr_temperature=args.mbr_temp,
        )
        res = score(preds, val_gold)
        elapsed = time.time() - t0
        print(
            f"[rerank {args.run_name} | mbr={args.mbr} | temp={args.mbr_temp} | w={args.weights}] ({elapsed:.1f}s) "
            f"CER={res['CER'] * 100:.2f}% | WER={res['WER'] * 100:.2f}% | EXACT={res['EXACT'] * 100:.2f}%"
        )
        out_csv = results_dir / f"dev_preds_{args.run_name}.csv"
        pd.DataFrame({"Franco": val_franco, "gold": val_gold, "pred": preds}).to_csv(
            out_csv, index=False, encoding="utf-8"
        )
        notes = f"rerank models={m_names}, w={args.weights}, mbr={args.mbr}, temp={args.mbr_temp}"
        _log_experiment(args.run_name, notes, res, results_dir / "experiments.csv")
        print(f"[saved] {out_csv} | logged -> {results_dir / 'experiments.csv'}")
        return

    if not args.checkpoints and not args.r2l_checkpoints:
        raise SystemExit("Pass --checkpoints (and/or --r2l-checkpoints), --pred-files, or --from-candidates.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _default_amp_dtype(device)

    l2r_w = [1.0] * len(args.checkpoints) if args.weights is None else args.weights
    r2l_w = [1.0] * len(args.r2l_checkpoints) if args.r2l_weights is None else args.r2l_weights
    if len(l2r_w) != len(args.checkpoints):
        raise SystemExit(f"--weights length ({len(l2r_w)}) must match --checkpoints ({len(args.checkpoints)}).")
    if len(r2l_w) != len(args.r2l_checkpoints):
        raise SystemExit(f"--r2l-weights length ({len(r2l_w)}) must match --r2l-checkpoints ({len(args.r2l_checkpoints)}).")

    l2r_bundle = []
    r2l_bundle = []
    l2r_names: list[str] = []
    r2l_names: list[str] = []
    for p, w in zip(args.checkpoints, l2r_w):
        m, sv, tv, _ = load_checkpoint(p, device=device)
        if getattr(m, "reverse_target", False):
            print(f"[load -> R2L] {Path(p).name} | arch={m.arch} | rev=True | w={w}")
            r2l_bundle.append((m, sv, tv, w))
            r2l_names.append(Path(p).name)
        else:
            print(f"[load L2R] {Path(p).name} | arch={m.arch} | rev=False | w={w}")
            l2r_bundle.append((m, sv, tv, w))
            l2r_names.append(Path(p).name)
    for p, w in zip(args.r2l_checkpoints, r2l_w):
        m, sv, tv, _ = load_checkpoint(p, device=device)
        print(f"[load R2L] {Path(p).name} | arch={m.arch} | rev={getattr(m, 'reverse_target', False)} | w={w}")
        r2l_bundle.append((m, sv, tv, w))
        r2l_names.append(Path(p).name)
    all_names = l2r_names + r2l_names

    def eval_split(val_path: Path, run_name: str, apply_clean: bool, save_cand: str = "") -> None:
        val_franco, val_gold = _load_val_sample(val_path, sample_size=args.val_size, seed=args.seed)
        t0 = time.time()
        preds = translate_ensemble(
            l2r_bundle,
            val_franco,
            r2l_bundle=r2l_bundle,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            batch_size=args.batch_size,
            apply_clean=apply_clean,
            pass_through_arabic=True,
            preserve_newlines=True,
            use_mbr=args.mbr,
            mbr_temperature=args.mbr_temp,
            show_progress=True,
            device=device,
            amp_dtype=amp_dtype,
            max_repeat_char=args.max_repeat_char,
            no_repeat_ngram=args.no_repeat_ngram,
            save_candidates_path=save_cand or None,
            model_names=all_names,
        )
        res = score(preds, val_gold)
        elapsed = time.time() - t0
        print(
            f"[ensemble {run_name} | {val_path.name} | beam={args.beam_size} | mbr={args.mbr} | temp={args.mbr_temp}] "
            f"({elapsed:.1f}s) CER={res['CER'] * 100:.2f}% | WER={res['WER'] * 100:.2f}% | EXACT={res['EXACT'] * 100:.2f}%"
        )
        out_csv = results_dir / f"dev_preds_{run_name}.csv"
        pd.DataFrame({"Franco": val_franco, "gold": val_gold, "pred": preds}).to_csv(
            out_csv, index=False, encoding="utf-8"
        )
        notes = (
            f"l2r={[Path(p).name for p in args.checkpoints]}, "
            f"r2l={[Path(p).name for p in args.r2l_checkpoints]}, "
            f"beam={args.beam_size}, mbr={args.mbr}, temp={args.mbr_temp}, val={val_path.name}({len(val_franco)})"
        )
        _log_experiment(run_name, notes, res, results_dir / "experiments.csv")
        print(f"[saved] {out_csv} | logged -> {results_dir / 'experiments.csv'}")

    eval_split(Path(args.val), args.run_name, apply_clean=args.apply_clean, save_cand=args.save_candidates)
    if args.val_raw and Path(args.val_raw).exists():
        eval_split(Path(args.val_raw), f"{args.run_name}_raw_val", apply_clean=True)


if __name__ == "__main__":
    main()
