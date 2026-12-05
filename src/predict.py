#!/usr/bin/env python3
"""Predict Ham-dibirih codepoints from v5-hybrid spellings with the trained
reverse decoder (beam 5 by default).

Usage:
  python src/predict.py --line0            # the 37 Minuy Khirad line-0 words
  python src/predict.py --spelling "nʾm"  # one spelling
  python src/predict.py --words words.json # [{"word":..,"spelling":..}, ...]
Line-0 mode compares against the Pārsīg reference Texts
(ZWNJ/tatweel-insensitive) and writes results/line0_predictions.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
from seq2seq import Encoder, Decoder, encode, beam_decode_lp

ZWNJ = '\u200c'
TATWEEL = '\u0640'


def clean(s):
    return s.replace(ZWNJ, '').replace(TATWEEL, '')


def load_model(device):
    ck = torch.load(ROOT / 'checkpoints' / 'reverse_decoder_checkpoint.pt',
                    map_location=device, weights_only=False)
    enc = Encoder(len(ck['in_stoi']), 64, 128, 0.2)
    dec = Decoder(len(ck['out_stoi']), 64, 128, 0.2, copy=False)
    enc.load_state_dict(ck['enc'])
    dec.load_state_dict(ck['dec'])
    enc.eval()
    dec.eval()
    return ck, enc, dec


def predict(enc, dec, ck, spelling, device, width=5):
    pred, lp = beam_decode_lp(enc, dec, encode(spelling, ck['in_stoi']),
                              ck['in_stoi'], ck['in_itos'], ck['out_itos'],
                              ck['out_stoi'], device, width=width)
    return pred, lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--line0', action='store_true')
    ap.add_argument('--spelling', default=None)
    ap.add_argument('--words', default=None)
    ap.add_argument('--width', type=int, default=5)
    args = ap.parse_args()
    device = torch.device('cpu')
    torch.set_num_threads(2)
    ck, enc, dec = load_model(device)

    if args.spelling is not None:
        pred, lp = predict(enc, dec, ck, args.spelling, device, args.width)
        print(f'{args.spelling} -> {pred}  (avg lp {lp:.3f})')
        return

    if args.line0:
        items = json.load(open(ROOT / 'data' / 'line0.json',
                               encoding='utf-8'))
    elif args.words:
        items = json.load(open(args.words, encoding='utf-8'))
    else:
        ap.error('give --line0, --spelling, or --words')

    out, n_match = [], 0
    for it in items:
        word, spelling = it['word'], it['spelling']
        pred, lp = predict(enc, dec, ck, spelling, device, args.width)
        row = {'word': word, 'spelling': spelling, 'pred': pred,
               'lp': round(lp, 3)}
        if 'ref' in it:
            row['ref'] = it['ref']
            row['match'] = clean(pred) == clean(it['ref'])
            n_match += int(row['match'])
        out.append(row)
        print(f"{word:15s} {spelling:12s} -> {pred:15s}"
              + (f" ref={clean(it['ref']):15s}"
                 f" {'MATCH' if row.get('match') else ''}"
                 if 'ref' in it else ''), flush=True)
    if args.line0:
        print(f'\nline-0 exact (ZWNJ-insensitive): {n_match}/{len(items)}',
              flush=True)
        json.dump(out, open(ROOT / 'results' / 'line0_predictions.json', 'w',
                            encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
