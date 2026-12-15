"""
bilstm_attn.py - character BiLSTM encoder-decoder with Luong attention.   (Person B)

Model:  Franco line (characters) -> 2-layer BiLSTM encoder -> 2-layer LSTM decoder
        with Luong attention (dot or general) -> Arabic line (characters).
Train it with src/train_bilstm.py. This file holds the vocabulary, the model, batched
greedy decoding and the team-contract function:

    predict(list_of_franco) -> list_of_arabic          (README team rule 5)

predict() loads the checkpoint from the env var BILSTM_CKPT if set, else models/bilstm_attn.pt,
else /kaggle/working/models/bilstm_attn.pt (train_bilstm.py's default --save_path).
Score it like every other model:
    BILSTM_CKPT=path/to/bilstm_attn.pt python -X utf8 src/evaluate.py --model bilstm_attn

Inference env vars (read by predict(); all optional, defaults = the original greedy behaviour):
    BILSTM_MAX_SRC_LEN=300   cut Franco lines longer than this at . ! ? ; , or space (default 600)
    BILSTM_BEAM=4            beam search instead of greedy (default 1)
    BILSTM_LEN_ALPHA=1.0     beam score = log-prob / length**alpha
    BILSTM_LM_PATH=models/char_lm_5.npz  BILSTM_LM_WEIGHT=0.3
                             rerank the beam's K hypotheses with the char n-gram LM (src/char_lm.py)

Feature representations (--feat_mode, for the feature-comparison experiment):
    trainable : nn.Embedding(V, emb_dim), learned from OUR data only (no external data)
    onehot    : fixed one-hot vector per character (frozen identity matrix, dim = V)
"""
import os
import re

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]

DEFAULT_CKPT = "models/bilstm_attn.pt"
KAGGLE_CKPT = "/kaggle/working/models/bilstm_attn.pt"
SENT_END = re.compile(r"(?<=[.!?؟…])\s+")   # same sentence cut as clean.py's long_line_split
# where predict() may cut a long line, best boundary first (the space after the punctuation)
SPLIT_LEVELS = [SENT_END, re.compile(r"(?<=[;؛])\s+"), re.compile(r"(?<=[,،])\s+"), re.compile(r"\s+")]
NEG_INF = float("-inf")


# ---------------- character vocabulary ----------------
def _codepoints(texts):
    """All characters of `texts` as one uint32 array of Unicode code points (fast, no Python loop)."""
    return np.frombuffer("".join(texts).encode("utf-32-le", "surrogatepass"), dtype=np.uint32)


class CharVocab:
    """Characters <-> ids. ids 0-3 are <pad> <sos> <eos> <unk>."""

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self._lut = None

    @classmethod
    def build(cls, texts, min_freq=1, chunk=200000):
        """Count characters in `texts` (chunked, so 3.9M lines fit in RAM); keep those seen >= min_freq."""
        counts = np.zeros(0x110000, dtype=np.int64)
        for i in range(0, len(texts), chunk):
            cps = _codepoints(texts[i:i + chunk])
            if len(cps):
                counts += np.bincount(cps, minlength=0x110000)
        keep = np.nonzero(counts >= min_freq)[0]
        keep = sorted(keep, key=lambda cp: -counts[cp])   # frequent characters get small ids
        return cls(SPECIALS + [chr(cp) for cp in keep])

    def __len__(self):
        return len(self.itos)

    def lut(self):
        if self._lut is None:
            self._lut = np.full(0x110000, UNK, dtype=np.int32)
            for i, c in enumerate(self.itos[len(SPECIALS):], len(SPECIALS)):
                self._lut[ord(c)] = i
        return self._lut

    def encode(self, text):
        return self.lut()[_codepoints([text])].tolist()

    def encode_many(self, texts, chunk=200000):
        """-> (flat int32 ids of all texts joined, int64 lengths). Text i is ids[offs[i]:offs[i]+lens[i]]."""
        lens = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
        parts = [self.lut()[_codepoints(texts[i:i + chunk])] for i in range(0, len(texts), chunk)]
        ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
        return ids, lens

    def decode(self, ids):
        """Stop at <eos>; skip <pad>/<sos>/<unk>."""
        out = []
        for i in ids:
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.itos[i])
        return "".join(out)


# ---------------- model ----------------
def make_embedding(vocab_size, emb_dim, feat_mode):
    if feat_mode == "trainable":
        return nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
    if feat_mode == "onehot":
        emb = nn.Embedding(vocab_size, vocab_size, padding_idx=PAD)
        with torch.no_grad():
            emb.weight.copy_(torch.eye(vocab_size))
            emb.weight[PAD].zero_()
        emb.weight.requires_grad_(False)   # fixed one-hot vectors, not learned
        return emb
    raise ValueError("feat_mode must be 'trainable' or 'onehot', got %r" % feat_mode)


class BiLSTMAttentionSeq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, feat_mode="trainable", emb_dim=128,
                 hidden_size=256, num_layers=2, dropout=0.2, attn="general"):
        super().__init__()
        if attn not in ("dot", "general"):
            raise ValueError("attn must be 'dot' or 'general'")
        H = hidden_size
        self.num_layers, self.hidden_size, self.attn = num_layers, H, attn
        self.src_emb = make_embedding(src_vocab_size, emb_dim, feat_mode)
        self.tgt_emb = make_embedding(tgt_vocab_size, emb_dim, feat_mode)
        # no dropout on fixed one-hot inputs (it would erase whole characters)
        self.emb_drop = nn.Dropout(dropout if feat_mode == "trainable" else 0.0)
        rnn_drop = dropout if num_layers > 1 else 0.0

        self.encoder = nn.LSTM(self.src_emb.embedding_dim, H, num_layers, batch_first=True,
                               bidirectional=True, dropout=rnn_drop)
        self.bridge_h = nn.Linear(2 * H, H)     # [fwd; bwd] final state -> decoder initial state
        self.bridge_c = nn.Linear(2 * H, H)
        self.enc_proj = nn.Linear(2 * H, H, bias=False)   # encoder outputs -> decoder space
        self.decoder = nn.LSTM(self.tgt_emb.embedding_dim, H, num_layers, batch_first=True,
                               dropout=rnn_drop)
        self.attn_W = nn.Linear(H, H, bias=False) if attn == "general" else None
        self.combine = nn.Linear(2 * H, H)      # Luong: h~ = tanh(Wc [context; h_dec])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(H, tgt_vocab_size)

    def encode(self, src, src_lens):
        """src (B,S) ids, src_lens (B,) -> keys (B,S,H), mask (B,S), decoder init state."""
        B, S = src.shape
        emb = self.emb_drop(self.src_emb(src))
        packed = pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.encoder(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=S)   # (B,S,2H)

        def bridge(state, layer):
            state = state.view(self.num_layers, 2, B, self.hidden_size)      # (L, dir, B, H)
            return torch.tanh(layer(torch.cat([state[:, 0], state[:, 1]], dim=-1))).contiguous()

        return self.enc_proj(out), src != PAD, (bridge(h, self.bridge_h), bridge(c, self.bridge_c))

    def attend(self, dec_out, keys, mask):
        """Luong attention. dec_out (B,T,H) -> logits (B,T,V)."""
        query = self.attn_W(dec_out) if self.attn_W is not None else dec_out
        scores = torch.bmm(query, keys.transpose(1, 2)).float()             # (B,T,S), fp32 softmax
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(keys.dtype)
        context = torch.bmm(weights, keys)                                   # (B,T,H)
        h_tilde = torch.tanh(self.combine(torch.cat([context, dec_out], dim=-1)))
        return self.out(self.drop(h_tilde))

    def forward(self, src, src_lens, tgt_in):
        """Teacher forcing: the decoder reads the gold previous characters (<sos> y1 .. yn)."""
        keys, mask, state = self.encode(src, src_lens)
        dec_out, _ = self.decoder(self.emb_drop(self.tgt_emb(tgt_in)), state)
        return self.attend(dec_out, keys, mask)

    @torch.no_grad()
    def greedy_decode(self, src, src_lens, max_len, ban_first=()):
        """Batched greedy decoding -> (B, <=max_len) ids (each row ends at its first <eos>).
        At step 0, for every non-empty input, <eos> and the other specials (plus the ids in
        `ban_first`, e.g. the space) are masked to -inf, so a non-empty line never decodes to ""."""
        keys, mask, state = self.encode(src, src_lens)
        B = src.size(0)
        tok = torch.full((B, 1), SOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        V = self.out.out_features
        ban = torch.zeros(V, dtype=torch.bool, device=src.device)
        ban[[PAD, SOS, EOS, UNK, *ban_first]] = True
        first_mask = (src_lens.to(src.device) > 0)[:, None] & ban[None, :]   # (B, V)
        steps = []
        for t in range(max_len):
            dec_out, state = self.decoder(self.tgt_emb(tok), state)
            logits = self.attend(dec_out, keys, mask)[:, -1]
            if t == 0:
                logits = logits.masked_fill(first_mask, float("-inf"))
            tok = logits.argmax(-1, keepdim=True)
            tok = tok.masked_fill(done[:, None], PAD)
            steps.append(tok)
            done |= tok.squeeze(1) == EOS
            if done.all():
                break
        return torch.cat(steps, dim=1)

    @torch.no_grad()
    def beam_decode(self, src, src_lens, limits, beam, ban_first=(), len_alpha=1.0):
        """Batched beam search: K = `beam` hypotheses per line, all lines decoded together.
        A hypothesis's score is its summed log-prob / (length incl. <eos>) ** len_alpha, so short
        outputs are not favoured. limits (B,) = max output length per line (forced <eos> there).
        Returns (ids (B, K, T) of the K best FINISHED hypotheses, without <eos>, PAD-filled;
                 scores (B, K) length-normalised, -inf for an empty slot), best first."""
        dev = src.device
        B, K = src.size(0), beam
        keys, mask, (h, c) = self.encode(src, src_lens)
        keys, mask = keys.repeat_interleave(K, 0), mask.repeat_interleave(K, 0)
        h, c = h.repeat_interleave(K, 1), c.repeat_interleave(K, 1)
        V = self.out.out_features
        limits = torch.as_tensor(limits, device=dev)
        ban0 = torch.zeros(V, dtype=torch.bool, device=dev)   # step 0: never end / start with a space
        ban0[[PAD, SOS, EOS, UNK, *ban_first]] = True
        never = torch.zeros(V, dtype=torch.bool, device=dev)
        never[[PAD, SOS]] = True

        scores = torch.full((B, K), NEG_INF, device=dev)
        scores[:, 0] = 0.0                       # one live hypothesis per line at the start
        fin_score = torch.full((B, K), NEG_INF, device=dev)
        fin_step = torch.zeros((B, K), dtype=torch.long, device=dev)   # = number of real tokens
        fin_beam = torch.zeros((B, K), dtype=torch.long, device=dev)   # beam it came from
        beam_ids = torch.arange(K, device=dev).expand(B, K)
        row0 = torch.arange(B, device=dev)[:, None] * K
        parents, tokens = [], []
        tok = torch.full((B * K, 1), SOS, dtype=torch.long, device=dev)
        for t in range(int(limits.max())):
            dec_out, (h, c) = self.decoder(self.tgt_emb(tok), (h, c))
            logp = torch.log_softmax(self.attend(dec_out, keys, mask)[:, -1].float(), dim=-1)
            logp = logp.view(B, K, V).masked_fill(ban0 if t == 0 else never, NEG_INF)
            cand = scores[:, :, None] + logp                                   # (B, K, V)

            # 1) each live hypothesis + <eos> is a finished candidate: keep the K best finished
            eos_score = cand[:, :, EOS] / float(t + 1) ** len_alpha
            pool = torch.cat([fin_score, eos_score], 1).topk(K, dim=1)
            fin_score = pool.values
            fin_step = torch.cat([fin_step, torch.full_like(fin_step, t)], 1).gather(1, pool.indices)
            fin_beam = torch.cat([fin_beam, beam_ids], 1).gather(1, pool.indices)

            # 2) the K best continuations (no <eos>; nothing at all once a line hits its limit)
            cand[:, :, EOS] = NEG_INF
            cand[t >= limits - 1] = NEG_INF
            top = cand.view(B, K * V).topk(K, dim=1)
            scores, parent, token = top.values, top.indices // V, top.indices % V
            # a line is done when its worst kept finished hypothesis beats its best live one
            best_live = scores.max(1).values
            done = (fin_score.min(1).values > best_live / float(t + 1) ** len_alpha) | (best_live == NEG_INF)
            scores = scores.masked_fill(done[:, None], NEG_INF)
            parents.append(parent)
            tokens.append(token)
            if bool(done.all()):
                break
            sel = (row0 + parent).view(-1)
            h, c = h[:, sel], c[:, sel]
            tok = token.view(-1, 1)

        # follow the back-pointers of every finished hypothesis
        P, Tk = torch.stack(parents), torch.stack(tokens)                      # (T, B, K)
        out = torch.full((B, K, len(tokens)), PAD, dtype=torch.long, device=dev)
        cur = fin_beam.clone()
        for s in range(len(tokens) - 1, -1, -1):
            real = s < fin_step                                               # positions 0..len-1
            out[:, :, s] = torch.where(real, Tk[s].gather(1, cur), out[:, :, s])
            cur = torch.where(real, P[s].gather(1, cur), cur)
        return out, fin_score


# ---------------- inference helpers (shared by train_bilstm.py and predict) ----------------
def _split_units(text, limit, level=0):
    """Recursively cut `text` into units <= limit, trying the boundaries in SPLIT_LEVELS order
    (sentence end, then ; then , then space); a single word longer than limit is hard-cut."""
    if len(text) <= limit:
        return [text]
    if level == len(SPLIT_LEVELS):
        return [text[i:i + limit] for i in range(0, len(text), limit)]
    parts = [p for p in SPLIT_LEVELS[level].split(text) if p]
    units = []
    for p in parts:
        units += _split_units(p, limit, level + 1)
    return units


def split_for_model(text, limit):
    """Cut a line longer than `limit` chars into pieces <= limit at the most natural boundary
    (. ! ? ؟ …, then ; ؛, then , ،, then space), then pack neighbouring units back together
    (joined with one space) so each piece is as close to `limit` as possible.
    Joining the pieces with " " gives back the line (cleaned input has single spaces)."""
    if len(text) <= limit:
        return [text]
    units = _split_units(text, limit)
    pieces, cur = [], ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > limit:
            pieces.append(cur)
            cur = u
        else:
            cur = u if not cur else cur + " " + u
    if cur:
        pieces.append(cur)
    return pieces


def translate(model, src_vocab, tgt_vocab, sentences, device, max_src_len=600,
              max_tokens=24000, max_batch=256, beam=1, lm=None, lm_weight=0.0, len_alpha=1.0):
    """Franco lines -> Arabic lines, in the SAME order as the input.
    Long lines are cut into pieces <= max_src_len and the outputs joined with a space.
    Batches are formed by length (longest first) with at most max_tokens source characters each
    (divided by `beam` for beam search).
    beam == 1: greedy decoding (the original behaviour).
    beam > 1 : beam search; the K finished hypotheses are ranked by
               model score (log-prob / length**len_alpha) + lm_weight * lm.score_texts (per-char log-prob)."""
    pieces, owner = [], []
    for i, s in enumerate(sentences):
        for p in split_for_model(str(s), max_src_len):
            pieces.append(p)
            owner.append(i)
    out_pieces = [""] * len(pieces)
    order = sorted((j for j, p in enumerate(pieces) if p.strip()), key=lambda j: -len(pieces[j]))

    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    ban_first = [tgt_vocab.stoi[c] for c in (" ",) if c in tgt_vocab.stoi]   # no answer starts with a space
    use_lm = beam > 1 and lm is not None and lm_weight != 0.0
    k = 0
    while k < len(order):
        longest = len(pieces[order[k]])
        n = max(1, min(max_batch, max_tokens // (max(longest, 1) * max(beam, 1))))
        idx = order[k:k + n]
        k += n
        enc = [src_vocab.encode(pieces[j]) for j in idx]
        lens = torch.tensor([len(e) for e in enc], dtype=torch.long)
        src = torch.full((len(enc), int(lens.max())), PAD, dtype=torch.long)
        for r, e in enumerate(enc):
            src[r, :len(e)] = torch.tensor(e, dtype=torch.long)
        # Arabic is never much longer than Franco (clean.py keeps ratio franco/arabic >= 0.7)
        limits = (lens.float() * 1.5 + 10).long().tolist()
        if beam <= 1:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                ids = model.greedy_decode(src.to(device), lens.to(device), max(limits),
                                          ban_first).cpu().tolist()
            for r, j in enumerate(idx):
                out_pieces[j] = tgt_vocab.decode(ids[r][:limits[r]])
            continue

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            hyp_ids, hyp_scores = model.beam_decode(src.to(device), lens.to(device), limits, beam,
                                                    ban_first, len_alpha)
        hyp_ids, hyp_scores = hyp_ids.cpu().tolist(), hyp_scores.float().cpu().numpy()
        cands = [[(tgt_vocab.decode(hyp_ids[r][q]), float(hyp_scores[r][q]))
                  for q in range(beam) if np.isfinite(hyp_scores[r][q])] for r in range(len(idx))]
        if use_lm:   # one vectorised LM call for every candidate of the batch
            flat = [text for cs in cands for text, _ in cs]
            lm_scores = iter(lm.score_texts(flat).tolist())
            cands = [[(text, s + lm_weight * next(lm_scores)) for text, s in cs] for cs in cands]
        for r, j in enumerate(idx):
            out_pieces[j] = max(cands[r], key=lambda x: x[1])[0] if cands[r] else ""
    model.train(was_training)

    outputs = [[] for _ in sentences]
    for j, i in enumerate(owner):
        if out_pieces[j]:
            outputs[i].append(out_pieces[j])
    return [" ".join(o) for o in outputs]


def save_checkpoint(path, model, src_vocab, tgt_vocab, hparams, extra=None):
    """Weights + both vocabularies + hyperparameters in one .pt (only plain types: loads with weights_only)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ckpt = {"model_state": model.state_dict(), "src_itos": src_vocab.itos,
            "tgt_itos": tgt_vocab.itos, "hparams": dict(hparams), **(extra or {})}
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)   # never leave a half-written checkpoint


def load_checkpoint(path, device=None):
    """-> (model in eval mode, src_vocab, tgt_vocab, hparams, checkpoint dict)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    hp = ckpt["hparams"]
    src_vocab, tgt_vocab = CharVocab(ckpt["src_itos"]), CharVocab(ckpt["tgt_itos"])
    model = BiLSTMAttentionSeq2Seq(len(src_vocab), len(tgt_vocab), hp["feat_mode"], hp["emb_dim"],
                                   hp["hidden_size"], hp["num_layers"], hp["dropout"], hp["attn"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), src_vocab, tgt_vocab, hp, ckpt


def checkpoint_path():
    env = os.environ.get("BILSTM_CKPT")
    if env:
        return env
    for p in (DEFAULT_CKPT, KAGGLE_CKPT):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("no checkpoint: set BILSTM_CKPT or put it at %s" % DEFAULT_CKPT)


# ---------------- team contract ----------------
_loaded = None
_lm_cache = {}


def inference_settings(hp=None):
    """Read the inference env vars (all optional):
      BILSTM_MAX_SRC_LEN  cut longer Franco lines into pieces (default: the checkpoint's max_len = 600)
      BILSTM_BEAM         beam size (default 1 = greedy)
      BILSTM_LEN_ALPHA    length normalisation exponent for beam search (default 1.0)
      BILSTM_LM_PATH      char n-gram LM from src/char_lm.py (used only when BILSTM_BEAM > 1)
      BILSTM_LM_WEIGHT    weight of its per-char log-prob (default 0.0 = LM off)"""
    env = os.environ.get
    return {"max_src_len": int(env("BILSTM_MAX_SRC_LEN") or (hp or {}).get("max_len", 600)),
            "beam": int(env("BILSTM_BEAM") or 1),
            "len_alpha": float(env("BILSTM_LEN_ALPHA") or 1.0),
            "lm_path": env("BILSTM_LM_PATH") or None,
            "lm_weight": float(env("BILSTM_LM_WEIGHT") or 0.0)}


def _load_lm(path):
    if path not in _lm_cache:
        from char_lm import CharNgramLM
        _lm_cache[path] = CharNgramLM.load(path)
        print("bilstm_attn: loaded char LM %s (order %d)" % (path, _lm_cache[path].order))
    return _lm_cache[path]


def predict(sentences):
    """List of Franco lines -> list of Arabic lines (same length, same order).
    Used by evaluate.py and make_submission.py. Settings come from env vars (inference_settings)."""
    global _loaded
    if _loaded is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = checkpoint_path()
        model, src_vocab, tgt_vocab, hp, _ = load_checkpoint(path, device)
        _loaded = (model, src_vocab, tgt_vocab, hp, device)
        print("bilstm_attn: loaded %s (%s, %s)" % (path, hp["feat_mode"], device))
    model, src_vocab, tgt_vocab, hp, device = _loaded
    cfg = inference_settings(hp)
    lm = _load_lm(cfg["lm_path"]) if cfg["lm_path"] and cfg["beam"] > 1 and cfg["lm_weight"] else None
    print("bilstm_attn: max_src_len %d | beam %d | len_alpha %g | LM %s (weight %g)"
          % (cfg["max_src_len"], cfg["beam"], cfg["len_alpha"], cfg["lm_path"] if lm else "off",
             cfg["lm_weight"]))
    return translate(model, src_vocab, tgt_vocab, list(sentences), device,
                     max_src_len=cfg["max_src_len"], beam=cfg["beam"], lm=lm,
                     lm_weight=cfg["lm_weight"], len_alpha=cfg["len_alpha"])
