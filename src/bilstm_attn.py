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


# ---------------- inference helpers (shared by train_bilstm.py and predict) ----------------
def split_for_model(text, limit):
    """Cut a line longer than `limit` chars into pieces <= limit: whole sentences packed together
    (like clean.py's long_line_split), and on spaces if one sentence is still too long."""
    if len(text) <= limit:
        return [text]
    units = []
    for sent in SENT_END.split(text):
        if len(sent) <= limit:
            units.append(sent)
            continue
        cur = ""
        words = [w[i:i + limit] for w in sent.split(" ") for i in range(0, max(len(w), 1), limit)]
        for w in words:
            if cur and len(cur) + 1 + len(w) > limit:
                units.append(cur)
                cur = w
            else:
                cur = w if not cur else cur + " " + w
        if cur:
            units.append(cur)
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
              max_tokens=24000, max_batch=256):
    """Franco lines -> Arabic lines, in the SAME order as the input.
    Long lines are cut into pieces <= max_src_len and the outputs joined with a space.
    Batches are formed by length (longest first) with at most max_tokens source characters each."""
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
    k = 0
    while k < len(order):
        longest = len(pieces[order[k]])
        n = max(1, min(max_batch, max_tokens // max(longest, 1)))
        idx = order[k:k + n]
        k += n
        enc = [src_vocab.encode(pieces[j]) for j in idx]
        lens = torch.tensor([len(e) for e in enc], dtype=torch.long)
        src = torch.full((len(enc), int(lens.max())), PAD, dtype=torch.long)
        for r, e in enumerate(enc):
            src[r, :len(e)] = torch.tensor(e, dtype=torch.long)
        # Arabic is never much longer than Franco (clean.py keeps ratio franco/arabic >= 0.7)
        limits = (lens.float() * 1.5 + 10).long().tolist()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            ids = model.greedy_decode(src.to(device), lens.to(device), max(limits),
                                      ban_first).cpu().tolist()
        for r, j in enumerate(idx):
            out_pieces[j] = tgt_vocab.decode(ids[r][:limits[r]])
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


def predict(sentences):
    """List of Franco lines -> list of Arabic lines (same length, same order).
    Used by evaluate.py and make_submission.py."""
    global _loaded
    if _loaded is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = checkpoint_path()
        model, src_vocab, tgt_vocab, hp, _ = load_checkpoint(path, device)
        _loaded = (model, src_vocab, tgt_vocab, hp, device)
        print("bilstm_attn: loaded %s (%s, %s)" % (path, hp["feat_mode"], device))
    model, src_vocab, tgt_vocab, hp, device = _loaded
    return translate(model, src_vocab, tgt_vocab, list(sentences), device,
                     max_src_len=hp.get("max_len", 600))
