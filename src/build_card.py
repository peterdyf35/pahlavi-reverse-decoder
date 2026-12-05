#!/usr/bin/env python3
"""Build the line-0 comparison card for the reverse decoder (same layout
as Render 4: Pārsīg reference on top, model render below, Ham-dibirih
font base64-embedded)."""
import base64
import json
from pathlib import Path

ZWNJ = '\u200c'
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent

preds = json.load(open(ROOT / 'results' / 'line0_predictions.json',
                       encoding='utf-8'))
n_match = sum(1 for p in preds if p['match'])
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--font', default=None, help='Ham-dibirih .ttf file\n    (download from parsigdatabase.com and place at data/Ham-dib2.ttf)')
font_arg = ap.parse_args().font
font_path = Path(font_arg) if font_arg else ROOT / 'data' / 'Ham-dib2.ttf'
if not font_path.exists():
    raise SystemExit('Ham-dibirih font not found at %s. Download it from\n        https://parsigdatabase.com (served as /static/media/Ham-dib2.*.ttf)\n        and save it there, or pass --font <path>.' % font_path)
font_b64 = base64.b64encode(font_path.read_bytes()).decode()

CSS = """
@font-face{font-family:"HamDib";src:url(data:font/ttf;base64,%s);}
body{margin:0;background:#fff;font-family:"HamDib";direction:rtl;}
.card{width:1240px;margin:0 auto;padding:18px 22px;}
h1{font-family:sans-serif;font-size:20px;text-align:center;margin:4px 0 2px;}
.sub{font-family:sans-serif;font-size:13px;text-align:center;color:#555;margin:0 0 14px;}
.row{border-top:1px solid #ddd;padding:10px 0 6px;}
.lbl{font-family:sans-serif;font-size:12px;color:#888;text-align:right;}
.ref{font-size:40px;line-height:1.5;text-align:right;}
.ren{font-size:40px;line-height:1.5;text-align:right;color:#1a3a8a;font-feature-settings:"liga" 0,"rlig" 0;}
.trl{font-family:sans-serif;font-size:13px;color:#444;text-align:right;direction:ltr;}
.w{display:inline-block;text-align:center;vertical-align:top;margin:0 5px;}
.n{display:block;font-family:sans-serif;font-size:11px;color:#999;line-height:1.3;}
.ren .n{color:#7a9bd6;}
""" % font_b64


TATWEEL = '\u0640'
# Reference rows: the Pārsīg Text VERBATIM (with its ZWNJ, tatweel, '/') --
# that is exactly how the site displays it, and the 22/37 card (message 726)
# had it right. Do NOT strip anything from the reference.
# Render rows: the model's plain codepoint strings. They are rendered with
# ligatures off ("liga" 0, "rlig" 0 -- see .ren CSS) so lam+alef does not
# merge into the Arabic lam-alef ligature, while cursive joining
# (init/medi/fina) stays on. No ZWNJ is inserted: the font draws U+200C as
# a visible thin stroke ('zeronojoin'), which is what produced the phantom
# extra letter at the start of pad in the first place.


rows = [(0, 10), (10, 20), (20, 30), (30, 37)]
html = ['<!DOCTYPE html><html lang="fa"><head><meta charset="utf-8"><style>',
        CSS, '</style></head><body><div class="card">',
        '<h1>مینوی خرد — مقدمه، سطر ۰ — رندر Ham-dibirih (دیکودر معکوس)</h1>',
        f'<p class="sub">بالا: متن پارسیگ (Ham-dibirih) — پایین: خروجی دیکودر معکوس '
        f'(املای هیبرید v5 → کدپوینت، beam 5) — تطابق دقیق: {n_match}/37 '
        f'(ترجمهٔ معکوس حرف‌به‌حرف: ۱۰/۳۷) — شمارهٔ هر واژه بالای آن نوشته شده است</p>']
for ri, (a, b) in enumerate(rows):
    chunk = preds[a:b]
    # Numbered words (1-37, sequential across the whole line) so the user
    # can refer to mistakes by number; the same index sits above the
    # reference word and above the rendered word.
    ref = ''.join(f'<span class="w"><span class="n">{a + i + 1}</span>'
                  f'{p["ref"]}</span>' for i, p in enumerate(chunk))
    ren = ''.join(f'<span class="w"><span class="n">{a + i + 1}</span>'
                  f'{p["pred"]}</span>' for i, p in enumerate(chunk))
    trl = ' '.join(p['word'] for p in chunk)
    html.append(f'<div class="row"><div class="lbl">سطر {ri + 1} — مرجع پارسیگ</div>'
                f'<div class="ref">{ref}</div>'
                f'<div class="lbl">سطر {ri + 1} — رندر دیکودر معکوس (Ham-dibirih)</div>'
                f'<div class="ren">{ren}</div>'
                f'<div class="trl">{trl}</div></div>')
html.append('</div></body></html>')

out_dir = ROOT / 'docs'
out_dir.mkdir(exist_ok=True)
(out_dir / 'compare-mxk0-revdec.html').write_text(''.join(html),
                                                 encoding='utf-8')
print('wrote', out_dir / 'compare-mxk0-revdec.html')
print(f'card written, exact {n_match}/37')
