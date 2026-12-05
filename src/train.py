#!/usr/bin/env python3
"""Train the reverse decoder: v5-hybrid spelling -> Ham-dibirih codepoints.

Model: GRU encoder-decoder + Bahdanau attention, char-level, NO copy
(input and output alphabets are disjoint: Latin/ʾ vs Arabic-block).
Same recipe as the spelling model v5 (emb 64, hidden 128, dropout 0.2,
lr 0.003, batch 128, teacher forcing 0.5) but:
  - checkpoint selection on DEV ONLY (greedy exact match);
  - TEST is touched exactly once, at the end, with the best-dev checkpoint;
  - no test numbers are printed during training.
Splits come from reverse_dataset.json (line-based, same as the decoder).
"""
import argparse
import json, random, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = ROOT / 'data'
CKPT_DIR = ROOT / 'checkpoints'
RES_DIR = ROOT / 'results'
sys.path.insert(0, str(SRC))
from seq2seq import (Encoder, Decoder, encode, greedy_decode,
                     beam_decode_lp, pad_batch, build_vocab,
                     PAD, SOS, EOS, UNK)

SEED = 42
EPOCHS_MAX = 30
BATCH = 128
EVAL_EVERY = 2
PATIENCE_EVALS = 4


def levenshtein(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[lb]


def evaluate(enc, dec, pairs, in_stoi, in_itos, out_itos, out_stoi,
             device, decode_fn):
    """pairs: list of (spelling, text). Returns (exact, char_acc, preds)."""
    enc.eval(); dec.eval()
    exact = 0
    char_acc_sum = 0.0
    preds = []
    with torch.no_grad():
        for spelling, text in pairs:
            pred = decode_fn(enc, dec, encode(spelling, in_stoi),
                             in_stoi, in_itos, out_itos, out_stoi, device)
            if isinstance(pred, tuple):
                pred = pred[0]
            preds.append(pred)
            if pred == text:
                exact += 1
            d = levenshtein(pred, text)
            char_acc_sum += 1.0 - d / max(1, len(text), len(pred))
    return exact, char_acc_sum / max(1, len(pairs)), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', action='store_true',
                    help='continue from reverse_decoder_checkpoint.pt if it '
                         'exists (survives a VM replacement)')
    args = ap.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device('cpu')
    torch.set_num_threads(2)
    t0 = time.time()
    data = json.load(open(DATA / 'reverse_dataset.json', encoding='utf-8'))
    splits = data['splits']
    train = [(r['spelling'], r['text']) for r in splits['train']]
    dev = [(r['spelling'], r['text']) for r in splits['dev']]
    test = [(r['spelling'], r['text']) for r in splits['test']]
    # Drop empty spellings: the editorial mark "…" (U+2026) strips to ''
    # in the heuristic, and encode('') is an empty sequence, which crashes
    # the GRU in greedy_decode ("sequence length larger than 0").
    # 3 instances total (2 train, 1 dev, 0 test); none is a real word.
    for name, lst in (('train', train), ('dev', dev), ('test', test)):
        n0 = len(lst)
        lst[:] = [(s, t) for s, t in lst if s.strip()]
        if len(lst) != n0:
            print(f'dropped {n0 - len(lst)} empty-spelling rows from {name}',
                  flush=True)
    print(f'train={len(train)} dev={len(dev)} test={len(test)}', flush=True)

    in_stoi, in_itos = build_vocab(
        [{'spelling': s} for s, _ in train], 'spelling')
    out_stoi, out_itos = build_vocab(
        [{'text': t} for _, t in train], 'text')
    print(f'in vocab={len(in_stoi)} out vocab={len(out_stoi)}', flush=True)
    print('in chars:', ''.join(c for c in in_itos if len(c) == 1), flush=True)
    print('out chars:', ''.join(c for c in out_itos if len(c) == 1), flush=True)

    enc = Encoder(len(in_stoi), 64, 128, 0.2)
    dec = Decoder(len(out_stoi), 64, 128, 0.2, copy=False)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()),
                           lr=0.003)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    enc_train = [(encode(s, in_stoi), encode(t, out_stoi, add_eos=True))
                 for s, t in train]

    best = {'epoch': 0, 'dev_exact': -1}
    best_state = None
    no_improve = 0
    start_ep = 1
    ckpt_path = CKPT_DIR / 'reverse_decoder_checkpoint.pt'
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        enc.load_state_dict(ck['enc'])
        dec.load_state_dict(ck['dec'])
        best = {'epoch': ck.get('best_epoch', 0),
                'dev_exact': ck.get('dev_exact', -1)}
        best_state = {
            'enc': {k: v.cpu().clone() for k, v in enc.state_dict().items()},
            'dec': {k: v.cpu().clone() for k, v in dec.state_dict().items()},
        }
        start_ep = best['epoch'] + 1
        print(f"resumed from epoch {best['epoch']} "
              f"dev_exact={best['dev_exact']}", flush=True)
    for ep in range(start_ep, EPOCHS_MAX + 1):
        enc.train(); dec.train()
        random.shuffle(enc_train)
        tot_loss, nb = 0.0, 0
        for i in range(0, len(enc_train), BATCH):
            chunk = enc_train[i:i + BATCH]
            xs = pad_batch([c[0] for c in chunk], 0).to(device)
            ys = pad_batch([c[1] for c in chunk], 0).to(device)
            mask = (xs != 0)
            enc_out, h = enc(xs)
            dec_in = torch.cat([torch.full((len(chunk), 1), 1,
                                           dtype=torch.long),
                                ys[:, :-1]], dim=1).to(device)
            logits_all = []
            hh = h
            for t in range(dec_in.size(1)):
                use_tf = random.random() < 0.5
                y_t = dec_in[:, t:t + 1] if (t == 0 or use_tf) else \
                    logits_all[-1].argmax(dim=-1)
                lg, hh, _ = dec(y_t, hh, enc_out, mask)
                logits_all.append(lg)
            logits = torch.cat(logits_all, dim=1)
            loss = crit(logits.reshape(-1, logits.size(-1)), ys.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(dec.parameters()), 1.0)
            opt.step()
            tot_loss += loss.item()
            nb += 1
        print(f'epoch {ep}/{EPOCHS_MAX} loss={tot_loss / nb:.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
        if ep % EVAL_EVERY == 0 or ep == EPOCHS_MAX:
            d_exact, d_char, _ = evaluate(
                enc, dec, dev, in_stoi, in_itos, out_itos, out_stoi,
                device, greedy_decode)
            print(f'  dev greedy exact {d_exact}/{len(dev)} '
                  f'({100 * d_exact / len(dev):.1f}%) char_acc={d_char:.3f}',
                  flush=True)
            if d_exact > best['dev_exact']:
                best = {'epoch': ep, 'dev_exact': d_exact,
                        'dev_char': d_char}
                best_state = {
                    'enc': {k: v.cpu().clone()
                            for k, v in enc.state_dict().items()},
                    'dec': {k: v.cpu().clone()
                            for k, v in dec.state_dict().items()},
                }
                # Save immediately: a VM replacement kills the process and
                # everything not yet on disk is lost.
                torch.save({'best_epoch': ep, 'dev_exact': d_exact,
                            'in_stoi': in_stoi, 'out_stoi': out_stoi,
                            'in_itos': in_itos, 'out_itos': out_itos,
                            'enc': best_state['enc'],
                            'dec': best_state['dec']}, ckpt_path)
                print(f'  checkpoint saved (epoch {ep})', flush=True)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE_EVALS:
                    print(f'  early stop at epoch {ep}', flush=True)
                    break
    print(f'best dev: epoch {best["epoch"]} exact {best["dev_exact"]}/'
          f'{len(dev)}', flush=True)
    enc.load_state_dict(best_state['enc'])
    dec.load_state_dict(best_state['dec'])

    # TEST exactly once, with the best-dev checkpoint.
    train_sp = {s for s, _ in train}
    t_exact, t_char, t_preds = evaluate(
        enc, dec, test, in_stoi, in_itos, out_itos, out_stoi,
        device, greedy_decode)
    seen = [(s, t) for s, t in test if s in train_sp]
    unseen = [(s, t) for s, t in test if s not in train_sp]
    s_exact, _, _ = evaluate(enc, dec, seen, in_stoi, in_itos,
                             out_itos, out_stoi, device, greedy_decode)
    u_exact, u_char, _ = evaluate(enc, dec, unseen, in_stoi, in_itos,
                                  out_itos, out_stoi, device, greedy_decode)
    # beam-5 on test (same decode as inference will use)
    tb_exact, tb_char, tb_preds = evaluate(
        enc, dec, test, in_stoi, in_itos, out_itos, out_stoi,
        device, lambda *a: beam_decode_lp(*a, width=5))
    res = {
        'best_epoch': best['epoch'],
        'dev_exact': best['dev_exact'], 'dev_n': len(dev),
        'test_greedy_exact': t_exact, 'test_greedy_char_acc': round(t_char, 4),
        'test_n': len(test),
        'test_seen_exact': s_exact, 'test_seen_n': len(seen),
        'test_unseen_exact': u_exact, 'test_unseen_char_acc': round(u_char, 4),
        'test_unseen_n': len(unseen),
        'test_beam5_exact': tb_exact, 'test_beam5_char_acc': round(tb_char, 4),
        'test_oracle_exact': data['stats']['test_oracle_exact'],
        'config': {'model': 'GRU encoder-decoder + Bahdanau attention, '
                             'char-level, no copy',
                   'embedding': 64, 'hidden': 128, 'dropout': 0.2,
                   'lr': 0.003, 'batch': BATCH, 'teacher_forcing': 0.5,
                   'seed': SEED, 'beam_width': 5,
                   'checkpoint_selection': 'best DEV greedy exact; '
                   'test evaluated once at the end'},
    }
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    torch.save({'config': res['config'], 'in_stoi': in_stoi,
                'out_stoi': out_stoi, 'in_itos': in_itos,
                'out_itos': out_itos, 'enc': best_state['enc'],
                'dec': best_state['dec'],
                'best_epoch': best['epoch'],
                'dev_exact': best['dev_exact']},
               CKPT_DIR / 'reverse_decoder_checkpoint.pt')
    json.dump({'results': res,
               'test_preds_greedy': t_preds,
               'test_preds_beam5': tb_preds},
              open(RES_DIR / 'reverse_eval.json', 'w', encoding='utf-8'),
              ensure_ascii=False)
    print(f'DONE in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
