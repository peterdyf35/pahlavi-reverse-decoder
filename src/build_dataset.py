#!/usr/bin/env python3
"""Build the reverse-decoder dataset: (v5-hybrid spelling -> Ham-dibirih Text).

Input:
  - data/splits_decoder.json (Pārsīg pairs, already split by LINE;
    Text tokens are clean: no ZWNJ, no tatweel -- verified 2026-12-05)
  - word_spellings.json (word -> v5-hybrid spelling, same pipeline as
    inference: documented lexicon -> 3-seed ensemble beam 5 -> heuristic)
Output: reverse_dataset.json
  {split: [{spelling, text, word, line_split}...], stats: {...}}
Notes:
  - The same word can have several attested Texts (302/1715 test words).
    All instances are kept; the oracle ceiling (majority Text per word)
    is computed on test instances.
  - Line 0 of Minuy Khirad (the 37 render words) is in the TEST split,
    so it stays held-out for the reverse decoder too.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = ROOT / 'data'
SPLITS = json.load(open(DATA / 'splits_decoder.json'))
SPELL = json.load(open(DATA / 'word_spellings.json'))


def main():
    out = {}
    stats = {}
    for split in ('train_pairs', 'dev_pairs', 'test_pairs'):
        rows = []
        missing = []
        for text, word in SPLITS[split]:
            e = SPELL.get(word)
            if e is None:
                missing.append(word)
                continue
            rows.append({'spelling': e['spelling'], 'text': text,
                         'word': word, 'sp_src': e['source']})
        out[split.replace('_pairs', '')] = rows
        stats[split] = {'instances': len(rows), 'missing_words': len(set(missing)),
                        'unique_spellings': len({r['spelling'] for r in rows}),
                        'unique_texts': len({r['text'] for r in rows})}
        print(split, stats[split], flush=True)

    # oracle ceiling on test: majority Text per spelling, weighted by instances
    test = out['test']
    by_sp = defaultdict(Counter)
    for r in test:
        by_sp[r['spelling']][r['text']] += 1
    oracle_hits = sum(c.most_common(1)[0][1] for c in by_sp.values())
    stats['test_oracle_exact'] = oracle_hits
    stats['test_oracle_exact_pct'] = round(100 * oracle_hits / len(test), 2)
    # unseen-word split on test: spelling never in train
    train_sp = {r['spelling'] for r in out['train']}
    unseen = [r for r in test if r['spelling'] not in train_sp]
    stats['test_unseen_spellings'] = len(unseen)
    stats['test_unseen_spellings_pct'] = round(100 * len(unseen) / len(test), 2)
    # line-0 diagnostic words
    l0 = [r for r in test if r['word'] in
          'pad nām ud nērōg ayārīh ī dādār ohrmazd amahraspandān xwadāyān hudahišn hamāg yazadān mēnōgān gētīgān nēk ǰahišn xūb murwāg bawād nibēsēm dādestān mēnōg xrad kām'.split()]
    stats['test_line0_instances'] = len(l0)
    print('oracle exact on test instances:', oracle_hits, '/', len(test),
          f"({stats['test_oracle_exact_pct']}%)", flush=True)
    print('test unseen-spelling instances:', len(unseen),
          f"({stats['test_unseen_spellings_pct']}%)", flush=True)
    print('line-0 instances in test:', len(l0), flush=True)
    json.dump({'splits': out, 'stats': stats},
              open(DATA / 'reverse_dataset.json', 'w', encoding='utf-8'),
              ensure_ascii=False)
    print('saved reverse_dataset.json', flush=True)


if __name__ == '__main__':
    main()
