#!/usr/bin/env python3
"""Shared char-level seq2seq components (vendored from the v5 spelling
model's train_seq2seq_v3.py): GRU encoder-decoder with Bahdanau attention,
optionally a pointer-generator (copy=True). Used by the reverse decoder
(spelling -> Ham-dibirih codepoints, copy=False) and by the spelling
generator (v5 ensemble, copy=True).
"""
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, SOS, EOS, UNK = '<pad>', '<sos>', '<eos>', '<unk>'
SPECIALS = [PAD, SOS, EOS, UNK]


def build_vocab(pairs, key):
    chars = sorted({ch for p in pairs for ch in p[key]})
    stoi = {s: i for i, s in enumerate(SPECIALS)}
    for ch in chars:
        if ch not in stoi:
            stoi[ch] = len(stoi)
    return stoi, [s for s in SPECIALS] + [c for c in chars if c not in SPECIALS]


def encode(s, stoi, add_eos=False):
    ids = [stoi.get(ch, stoi[UNK]) for ch in unicodedata.normalize('NFC', s)]
    if add_eos:
        ids.append(stoi[EOS])
    return ids


def pad_batch(seqs, pad_id):
    mx = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (mx - len(s)) for s in seqs],
                        dtype=torch.long)


class Encoder(nn.Module):
    def __init__(self, vocab, emb, hidden, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(emb, hidden, batch_first=True)

    def forward(self, x):
        e = self.drop(self.emb(x))
        out, h = self.gru(e)
        return out, h


class Decoder(nn.Module):
    """Bahdanau-attention GRU decoder, optionally a pointer-generator.

    When copy=True, forward returns the MIXTURE distribution over the
    output vocab: p_gen * P_vocab + (1 - p_gen) * P_copy, where P_copy
    scatters the attention weights onto output-vocab indices via
    src_vocab_ids (the input characters mapped into the OUTPUT vocab;
    input chars absent from the output vocab map to -1 and are dropped
    from the copy distribution). forward returns (log_probs, h, alpha)
    where log_probs are log mixture probabilities.
    """

    def __init__(self, vocab, emb, hidden, dropout, copy=False):
        super().__init__()
        self.copy = copy
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Linear(hidden * 2, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)
        self.gru = nn.GRU(emb + hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden * 2, vocab)
        if copy:
            self.gen_gate = nn.Linear(hidden * 2 + emb, 1)

    def forward(self, y, h, enc_out, mask, src_vocab_ids=None):
        e = self.drop(self.emb(y))                    # (B, 1, E)
        score = self.v(torch.tanh(
            self.attn(torch.cat([h.transpose(0, 1).expand(-1, enc_out.size(1), -1),
                                 enc_out], dim=-1))))  # (B, T, 1)
        score = score.squeeze(-1).masked_fill(~mask, -1e9)
        alpha = F.softmax(score, dim=1)               # (B, T)
        ctx = torch.bmm(alpha.unsqueeze(1), enc_out)  # (B, 1, H)
        out, h = self.gru(torch.cat([e, ctx], dim=-1), h)
        logits = self.out(torch.cat([out, ctx], dim=-1))  # (B, 1, V)
        if not self.copy:
            return F.log_softmax(logits, dim=-1), h, alpha
        p_gen = torch.sigmoid(self.gen_gate(
            torch.cat([out, ctx, e], dim=-1)))        # (B, 1, 1)
        p_vocab = F.softmax(logits, dim=-1)
        # Copy distribution over the output vocab.
        copy_dist = torch.zeros_like(p_vocab)
        if src_vocab_ids is not None:
            # src_vocab_ids: (B, T) with -1 for unmapped chars.
            valid = src_vocab_ids >= 0
            idx = src_vocab_ids.clamp(min=0).unsqueeze(1)  # (B, 1, T)
            w = torch.where(valid, alpha, torch.zeros_like(alpha))
            copy_dist = copy_dist.scatter_add(2, idx, w.unsqueeze(1))
            copy_dist = copy_dist / copy_dist.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        mix = p_gen * p_vocab + (1 - p_gen) * copy_dist
        return torch.log(mix.clamp(min=1e-12)), h, alpha


def step_decode(dec, y, h, enc_out, mask, src_vocab_ids):
    """One decoder step returning (log_probs, new_h)."""
    return dec(y, h, enc_out, mask, src_vocab_ids)[:2]


def greedy_decode(enc, dec, src_ids, in_stoi, in_itos, out_itos, out_stoi,
                  device, max_len=16):
    enc.eval(); dec.eval()
    with torch.no_grad():
        x = torch.tensor([src_ids], dtype=torch.long, device=device)
        enc_out, h = enc(x)
        mask = torch.ones(1, len(src_ids), dtype=torch.bool, device=device)
        src_vocab = torch.tensor(
            [[out_stoi.get(c, -1) for c in
              [in_itos[i] for i in src_ids]]], dtype=torch.long,
            device=device)
        y = torch.tensor([[1]], dtype=torch.long, device=device)
        out = []
        for _ in range(max_len):
            logp, h = step_decode(dec, y, h, enc_out, mask, src_vocab)
            nxt = logp.argmax(-1).item()
            if nxt == 2:
                break
            out.append(out_itos[nxt])
            y = torch.tensor([[nxt]], dtype=torch.long, device=device)
    return ''.join(out)


def beam_decode(enc, dec, src_ids, in_stoi, in_itos, out_itos, out_stoi,
                device, width=5, max_len=16):
    enc.eval(); dec.eval()
    with torch.no_grad():
        x = torch.tensor([src_ids], dtype=torch.long, device=device)
        enc_out, h = enc(x)
        mask = torch.ones(1, len(src_ids), dtype=torch.bool, device=device)
        src_vocab = torch.tensor(
            [[out_stoi.get(c, -1) for c in
              [in_itos[i] for i in src_ids]]], dtype=torch.long,
            device=device)
        beams = [(0.0, [], h, torch.tensor([[1]], dtype=torch.long,
                                            device=device))]
        finished = []
        for _ in range(max_len):
            cands = []
            for lp, toks, hh, y in beams:
                logp, hh2 = step_decode(dec, y, hh, enc_out, mask, src_vocab)
                topv, topi = logp[0, 0].topk(width)
                for v, i in zip(topv.tolist(), topi.tolist()):
                    if i == 2:
                        finished.append((lp + v, toks))
                    else:
                        cands.append((lp + v, toks + [i], hh2,
                                      torch.tensor([[i]], dtype=torch.long,
                                                   device=device)))
            if not cands:
                break
            cands.sort(key=lambda c: c[0], reverse=True)
            beams = cands[:width]
        if finished:
            finished.sort(key=lambda f: f[0], reverse=True)
            best = finished[0][1]
        elif beams:
            best = max(beams, key=lambda b: b[0])[1]
        else:
            best = []
        return ''.join(out_itos[i] for i in best)


def beam_decode_lp(enc, dec, src_ids, in_stoi, in_itos, out_itos, out_stoi,
                   device, width=5, max_len=16):
    """Beam decode returning (best_string, avg_logprob_per_token)."""
    enc.eval(); dec.eval()
    with torch.no_grad():
        x = torch.tensor([src_ids], dtype=torch.long, device=device)
        enc_out, h = enc(x)
        mask = torch.ones(1, len(src_ids), dtype=torch.bool, device=device)
        src_vocab = torch.tensor(
            [[out_stoi.get(c, -1) for c in
              [in_itos[i] for i in src_ids]]], dtype=torch.long,
            device=device)
        beams = [(0.0, [], h, torch.tensor([[1]], dtype=torch.long,
                                            device=device))]
        finished = []
        for _ in range(max_len):
            cands = []
            for lp, toks, hh, y in beams:
                logp, hh2 = step_decode(dec, y, hh, enc_out, mask, src_vocab)
                topv, topi = logp[0, 0].topk(width)
                for v, i in zip(topv.tolist(), topi.tolist()):
                    if i == 2:
                        finished.append((lp + v, toks))
                    else:
                        cands.append((lp + v, toks + [i], hh2,
                                      torch.tensor([[i]], dtype=torch.long,
                                                   device=device)))
            if not cands:
                break
            cands.sort(key=lambda c: c[0], reverse=True)
            beams = cands[:width]
        if finished:
            finished.sort(key=lambda f: f[0], reverse=True)
            lp, toks = finished[0]
        elif beams:
            lp, toks = max(beams, key=lambda b: b[0])[:2]
        else:
            return '', -99.0
        s = ''.join(out_itos[i] for i in toks)
        return s, lp / max(1, len(toks))

