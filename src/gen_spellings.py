#!/usr/bin/env python3
"""Generate v5-hybrid spellings for all unique Pārsīg words (4,415).

Precedence per word (documented v5 hybrid, threshold -0.5 dev-tuned):
  1. documented lexicon (251 attested entries) -- attested
  2. v5 ensemble (3 seeds: 42, 7, 123; beam 5; vote by count then lp_sum)
  3. heuristic (converter transcription rule, reimplemented here from the
     converter's own code: initial vowel -> mater, medial/final vowels
     dropped, consonants kept; č->c, ǰ->j; editorial chars stripped)
     when ensemble voted_lp < -0.5.

The heuristic reimplementation is faithful to translit_to_book_pahlavi.py
_convert_part: medial/final vowels "are not written -> dropped silently";
initial vowels map via mapping.json vowels.initial (a/ā->ʾ, e/ē/i/ī->y,
o/ō->ʾw, u/ū->w). It is used ONLY for low-confidence words (step 3).

Output: word_spellings.json {word: {spelling, source, voted_lp, model_pred}}.
"""
import json, re, sys, time, unicodedata
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = ROOT / 'data'
CKPT_DIR = ROOT / 'checkpoints' / 'v5'
sys.path.insert(0, str(SRC))
from seq2seq import Encoder, Decoder, encode, beam_decode_lp

THRESHOLD = -0.5
CKPTS = ['seq2seq_v5_e2_copy_s42_checkpoint.pt',
         'seq2seq_v5_e2_copy_s7_checkpoint.pt',
         'seq2seq_v5_e2_copy_s123_checkpoint.pt']

INIT_MATER = {'a': 'ʾ', 'ā': 'ʾ', 'e': 'y', 'ē': 'y', 'i': 'y', 'ī': 'y',
              'o': 'ʾw', 'ō': 'ʾw', 'u': 'w', 'ū': 'w'}
VOWELS = set('aāeēiīoōuū')
STRIP_CHARS = '{}(),…’\'"'
SUBS = {'č': 'c', 'ǰ': 'j'}


def heuristic_spelling(word):
    """Converter transcription rule at the transliteration-alphabet level."""
    w = word.strip(STRIP_CHARS)
    # alternatives / clitics: first part only (documented, deterministic)
    w = re.split(r'[/=]', w)[0]
    w = w.strip(STRIP_CHARS)
    out = []
    seen_letter = False
    for ch in unicodedata.normalize('NFC', w):
        ch = SUBS.get(ch, ch)
        if ch.isalpha():
            if not seen_letter:
                seen_letter = True
                if ch in VOWELS:
                    out.append(INIT_MATER[ch])
                    continue
            else:
                if ch in VOWELS:
                    continue  # medial/final vowel dropped
            out.append(ch)
        elif ch == 'ˈ':
            continue
        elif ch in '-':
            out.append(ch)
        # other non-letters are dropped (editorial marks)
    return ''.join(out)


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    enc = Encoder(len(ck['in_stoi']), ck['config']['embedding'],
                  ck['config']['hidden'], ck['config']['dropout'])
    dec = Decoder(len(ck['out_stoi']), ck['config']['embedding'],
                  ck['config']['hidden'], ck['config']['dropout'],
                  copy=ck['config']['copy'])
    enc.load_state_dict(ck['enc'])
    dec.load_state_dict(ck['dec'])
    enc.eval(); dec.eval()
    return ck, enc, dec


def main():
    device = torch.device('cpu')
    torch.set_num_threads(2)
    s = json.load(open(DATA / 'splits_decoder.json'))
    words = sorted({trl for split in ('train_pairs', 'dev_pairs', 'test_pairs')
                    for _, trl in s[split]})
    print(f'unique words: {len(words)}', flush=True)

    lex = {}
    for line in open(DATA / 'lexicon-documented.jsonl', encoding='utf-8'):
        e = json.loads(line)
        lex[e['transliteration']] = e['written_form']
    print(f'documented lexicon: {len(lex)}', flush=True)

    models = [load_model(CKPT_DIR / p, device) for p in CKPTS]
    print(f'loaded {len(models)} checkpoints', flush=True)

    out = {}
    t0 = time.time()
    n_lex = n_mod = n_heur = 0
    for i, w in enumerate(words):
        if w in lex:
            out[w] = {'spelling': lex[w], 'source': 'lexicon',
                      'voted_lp': None, 'model_pred': None}
            n_lex += 1
            continue
        votes = {}
        for ck, enc, dec in models:
            pred, lp = beam_decode_lp(
                enc, dec, encode(w, ck['in_stoi']),
                ck['in_stoi'], ck['in_itos'], ck['out_itos'],
                ck['out_stoi'], device, width=5)
            v = votes.setdefault(pred, {'count': 0, 'lp_sum': 0.0})
            v['count'] += 1
            v['lp_sum'] += lp
        best, bv = max(votes.items(),
                       key=lambda kv: (kv[1]['count'], kv[1]['lp_sum']))
        voted_lp = bv['lp_sum'] / max(1, bv['count'])
        if voted_lp >= THRESHOLD:
            out[w] = {'spelling': best, 'source': 'model',
                      'voted_lp': round(voted_lp, 3), 'model_pred': best}
            n_mod += 1
        else:
            h = heuristic_spelling(w)
            out[w] = {'spelling': h, 'source': 'heuristic',
                      'voted_lp': round(voted_lp, 3), 'model_pred': best}
            n_heur += 1
        if (i + 1) % 500 == 0:
            print(f'{i + 1}/{len(words)}  lex={n_lex} model={n_mod} heur={n_heur}  '
                  f'{time.time() - t0:.0f}s', flush=True)
    json.dump(out, open(DATA / 'word_spellings.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'DONE lexicon={n_lex} model={n_mod} heuristic={n_heur} '
          f'in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
