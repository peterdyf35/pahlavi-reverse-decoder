# دیکودر معکوس پهلوی — Pahlavi Reverse Decoder

مدل seq2seq که **املای فارسی میانه** (خروجی هیبرید v5: واژه‌نامهٔ مستند ← آنسامبل
seq2seq سه‌سیده ← heuristic) را به **کدپوینت‌های Ham-dibirih** (خط کتابی،
font-mapped روی کدپوینت‌های عربی) تبدیل می‌کند.

انگیزه: ترجمهٔ معکوسِ حرف‌به‌حرف با نقشهٔ v3 روی سطر ۰ مقدمهٔ مینوی خرد فقط
۱۰/۳۷ تطابق دقیق می‌داد — چون کدگذاری Ham-dibirih حرف‌به‌حرف نیست (مثلاً `pad`
چهار نشانه دارد: فلاا) و `ʾ` اصلاً کدپوینت ندارد. مدل یادگرفته این نگاشت‌ها را
از داده درمی‌آورد.

## نتیجه‌ها (صادقانه)

| معیار | عدد |
|---|---|
| تست، beam-5، تطابق دقیق | **۵۰٫۳٪** (۳٬۴۴۱/۶٬۸۴۱) |
| تست، greedy، تطابق دقیق | ۴۵٫۵٪ (۳٬۱۱۵/۶٬۸۴۱) |
| تست، دقت حرف (beam-5) | ۰٫۷۵۴ |
| واژه‌های دیده‌شده (۶٬۳۷۹) | ۴۸٫۴٪ |
| واژه‌های واقعاً دیده‌نشده (۴۶۲) | **۶٫۷٪ (۳۱/۴۶۲)** |
| سقف oracle (پرشمارترین متن برای هر املا) | ۸۸٫۷٪ (۶٬۰۷۱/۶٬۸۴۱) |
| بهترین epoch روی dev | ۴ (۴۸٫۲٪، ‏۱٬۳۳۱/۲٬۷۶۱)، توقف زودهنگام در ۱۲ |
| سطر ۰ مینوی خرد (مقایسهٔ موضعی، beam-5) | **۲۲/۳۷** (قبلاً ۱۰/۳۷) |

نکتهٔ مهم: ۶٫۷٪ روی واژه‌های دیده‌نشده یعنی مدل فقط حفظ نکرده — خوانشِ
محتمل برای واژهٔ ندیده هم تولید می‌کند (برخلاف دیکدر واژگانی که ذاتاً ۰٪ بود).
سقف oracle زیر ۱۰۰٪ است چون ۳۰۲ از ۱٬۷۱۵ واژهٔ تست چند متنِ معتبر دارند.

نمونه‌های سطر ۰: `pad → فلاا` ✓، `dādār → صتغج` ✓ (‏ʾ را به غ نگاشت —
چیزی که نقشهٔ v3 نمی‌توانست بدهد)، `ohrmazd` کامل ✓؛
`amahraspandān` و `yazadān` فقط یک `ا` پایانی کم دارند؛ `nām` هنوز غلط
است (غم به‌جای فقثم). کارت مقایسه در [`docs/compare-mxk0-revdec.png`](docs/compare-mxk0-revdec.png).

## روش

- مدل: GRU encoder-decoder + توجه Bahdanau، سطح‌نویسه، **بدون copy**
  (الفبای ورودی و خروجی جدا هستند: لاتین/ʾ در برابر بلوک عربی).
  embedding ‏۶۴، hidden ‏۱۲۸، dropout ‏۰٫۲، lr ‏۰٫۰۰۳، batch ‏۱۲۸،
  teacher forcing ‏۰٫۵، seed ‏۴۲.
- انتخاب چک‌پوینت فقط روی **dev** (تطابق دقیق greedy)؛ تست دقیقاً یک بار
  در انتها ارزیابی شد.
- تقسیم train/dev/test خطی است (همان تقسیم دیکدر) — سطر ۰ مینوی خرد در
  تست است و دیده‌نشده باقی ماند.
- ورودی: املای هیبرید v5 (واژه‌نامهٔ مستند ۲۵۱ مدخلی ← آنسامبل v5 سه‌سیده
  با beam ‏۵ و آستانهٔ ‏−۰٫۵ ← heuristic).

## داده و منبع

- جفت‌های (متن، آوانویسی) از **Pārsīg Database** (‏https://parsigdatabase.com)
  استخراج شده‌اند؛ سایت استفاده از داده‌ها را «با ذکر منبع بلامانع» اعلام
  کرده و منبع در هر سطر provenance ذکر شده است.
- واژه‌نامهٔ مستند از KOSH/MPCD (مدخل‌ها منبع‌دارند).
- فونت Ham-dibirih در مخزن **نیست** (مجوزش نامشخص است) — برای ساخت کارت،
  فونت را از سایت پارسیگ بگیرید و در `data/Ham-dib2.ttf` بگذارید.

## ساختار

```
src/
  seq2seq.py        اجزای مشترک seq2seq (Encoder/Decoder/beam search)
  gen_spellings.py  تولید املای هیبرید v5 برای ۴٬۴۱۵ واژه (~۲۲ دقیقه)
  build_dataset.py  ساخت (املا ← متن) از جفت‌های پارسیگ
  train.py          آموزش (‎--resume برای ادامه بعد از تعویض ماشین)
  predict.py        پیش‌بینی؛ ‎--line0 برای ۳۷ واژهٔ سطر ۰
  build_card.py     ساخت کارت مقایسه (نیازمند فونت Ham-dibirih)
data/               جفت‌های پارسیگ، واژه‌نامه، املاها، دیتاست، سطر ۰
checkpoints/        چک‌پوینت دیکودر معکوس + سه چک‌پوینت آنسامبل v5
results/            reverse_eval.json + line0_predictions.json
docs/               کارت مقایسهٔ سطر ۰
```

## اجرا

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/predict.py --line0            # ۲۲/۳۷ روی سطر ۰
python src/predict.py --spelling "nʾm"   # یک املا
python src/train.py --resume             # آموزش کامل (~۱۶ دقیقه روی CPU)
```

## English summary

A char-level GRU seq2seq (Bahdanau attention, no copy) mapping Middle Persian
**spelling** (v5 hybrid: documented lexicon → 3-seed ensemble → heuristic) to
**Ham-dibirih codepoints** (Book Pahlavi, font-mapped onto Arabic codepoints),
trained on Pārsīg Database pairs with the decoder's line-based split. Test
(n=6,841): beam-5 exact **50.3%**, greedy 45.5%, seen words 48.4%, **truly
unseen words 6.7% (31/462)** — the model generalises rather than memorising;
oracle ceiling 88.7% (some spellings have several valid Texts). Minuy Khirad
intro line 0: **22/37** exact (vs 10/37 for char-level inverse translation).
Checkpoint selection on dev only; test evaluated once at the end.

## License

MIT for the code. Data files carry their own sources; see above.
