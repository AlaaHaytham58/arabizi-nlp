# Error analysis, Person D (task #30)

Fixed val sample `clean`, 20000 lines; system errors split into buckets (see src/d_analysis.py).
CER points of all buckets add up to the system's CER. A line whose word count matches gold has its
errors shared out over its wrong words (in proportion to each word's own edit distance).

## R2 w2v_rerank_join-el-b-l-w

| Bucket | CER points | share of all char errors | example(s) |
|---|---|---|---|
| (a) gold word not among the candidates (ceiling) | 0.61 | 8.2% | `mota7awween` -> متساويين (gold متهورين; cands: متهاونين 0.33, متساويين 0.33, متوازيين 0.33)<br>`lel3adlat` -> للعضلات (gold لعضلة; cands: للعضلات 0.90, للعدلات 0.08, المضادة 0.03) |
| (b) gold among the candidates, wrong one chosen | 0.78 | 10.4% | `2an` -> قناة (gold أن; cands: قناة 0.30, قانون 0.18, أن 0.14, إن 0.13)<br>`ally` -> اللي (gold التي; cands: اللي 0.95, اللى 0.01, التي 0.01, الذي 0.00) |
| (c) unseen Franco word (k-NN / letter rules / copied) | 0.87 | 11.6% | `'6'6loq` -> أفضل (gold استكشاف; cands: أول 0.33, أفضل 0.33, إلخ 0.33)<br>`almery5` -> للمريخ (gold المريخ; cands: المريخ 0.37, للمريخ 0.34, والمريخ 0.21, لمريخ 0.07) |
| (d) line word count differs from gold (alignment) | 4.99 | 66.6% | `Mohem gedan ennak tezour doctor abl matas2ar.` -> مهم جداً إنك تزور دكتور قبل ماتسقفش. (gold مهم جداً إنك تزور دكتور قبل ما تسافر.)<br>`- Wa3yena bekol mawqeef bnt3'aralo, w b3deen` -> - وعينا بكل موقف بنتعلم، وبعدين (gold - وعينا بكل موقف بنتعرض له، وبعدين) |
| (e) spelling variant only (hamza, ة/ه, ى/ي, diacritics) | 0.13 | 1.8% | `wro2sa2'` -> وَرُؤَسَاءُ (gold ورؤساء; cands: وَرُؤَسَاءُ 1.00)<br>`shoghlem` -> شغلهم (gold شغَلهم; cands: شغلهم 0.95, شغلم 0.02, شغلههم 0.01, و 0.01) |
| (f) punctuation / spacing | 0.11 | 1.5% | `;` -> ؛ (gold ;; cands: ؛ 0.19, ; 0.11, في 0.01, و 0.01)<br>`elbrya` -> البرية (gold .; cands: البرية 0.99, البريه 0.00, الحيوانات 0.00, للحياة 0.00) |
| (g) line copied as-is (already Arabic / no letters) | 0.00 | 0.0% |  |
| **total** | **7.49** | 100% | |

Word level, on lines whose word count matches gold: 354,116 words, 43,691 wrong (12.34%); gold among the candidates for **93.44%** of all words (ceiling); wrong words by bucket: a 11,780, b 14,751, c 10,861, e 3,764, f 2,535.
Of the spelling-variant words (e), gold was among the candidates for 3,315.

## tagger word_tagger_all_v2

| Bucket | CER points | share of all char errors | example(s) |
|---|---|---|---|
| (a) gold word not among the candidates (ceiling) | 0.63 | 8.2% | `mota7awween` -> متساويين (gold متهورين; cands: متهاونين 0.33, متساويين 0.33, متوازيين 0.33)<br>`lel3adlat` -> للعضلات (gold لعضلة; cands: للعضلات 0.90, للعدلات 0.08, المضادة 0.03) |
| (b) gold among the candidates, wrong one chosen | 0.57 | 7.5% | `di` -> دي (gold هي; cands: دي 0.97, دى 0.00, هذه 0.00, هي 0.00)<br>`a3da2'` -> أعداء (gold أعضاء; cands: أعداء 0.62, أعضاء 0.25, للبيئة 0.12) |
| (c) unseen Franco word (k-NN / letter rules / copied) | 0.90 | 11.7% | `'6'6loq` -> أفضل (gold استكشاف; cands: أول 0.33, أفضل 0.33, إلخ 0.33)<br>`'awloya` -> الأولوية (gold أولوية; cands: الأولوية 0.40, أولوية 0.22, كأولوية 0.19, أولوني 0.16) |
| (d) line word count differs from gold (alignment) | 5.34 | 69.5% | `Mohem gedan ennak tezour doctor abl matas2ar.` -> مهم جداً إنك تزور دكتور قبل ماتسقفش. (gold مهم جداً إنك تزور دكتور قبل ما تسافر.)<br>`- Wa3yena bekol mawqeef bnt3'aralo, w b3deen` -> - وعينا بكل موقف بنتعرض، وبعدين (gold - وعينا بكل موقف بنتعرض له، وبعدين) |
| (e) spelling variant only (hamza, ة/ه, ى/ي, diacritics) | 0.13 | 1.7% | `wro2sa2'` -> وَرُؤَسَاءُ (gold ورؤساء; cands: وَرُؤَسَاءُ 1.00)<br>`shoghlem` -> شغلهم (gold شغَلهم; cands: شغلهم 0.95, شغلم 0.02, شغلههم 0.01, و 0.01) |
| (f) punctuation / spacing | 0.11 | 1.5% | `elbrya` -> البرية (gold .; cands: البرية 0.99, البريه 0.00, الحيوانات 0.00, للحياة 0.00)<br>`.` -> . (gold في; cands: . 0.98, " 0.00, في 0.00, أنا 0.00) |
| (g) line copied as-is (already Arabic / no letters) | 0.00 | 0.0% |  |
| **total** | **7.68** | 100% | |

Word level, on lines whose word count matches gold: 354,116 words, 39,418 wrong (11.13%); gold among the candidates for **93.44%** of all words (ceiling); wrong words by bucket: a 11,759, b 10,786, c 10,855, e 3,595, f 2,423.
Of the spelling-variant words (e), gold was among the candidates for 3,111.

## (d) lines whose word count differs from gold (R2)

Word alignment of R2's words to gold (1-1, 2-1 = two of our words are ONE gold word, 1-2 = one of our words is TWO gold words, del = our extra word, ins = gold word we have nothing for): 1-2 7,787, 2-1 6,136, ins 79, del 39.

- **2-1**, most common Franco tokens: `be` 888, `wel` 811, `;` 340, `,` 287, `.` 204, `ll` 182, `fe` 135, `elly` 123, `w` 121, `:` 101, `en` 95, `-` 90, `da` 88, `men` 81, `fa` 75, `ma` 70, `de` 65, `shakl` 58, `momken` 57, `mn` 55
- **1-2**, most common Franco tokens: `momken` 68, `.` 62, `elly` 62, `el7amdellah` 55, `en` 52, `,` 41, `fe` 40, `el7amdolelah` 32, `law` 26, `3'eer` 22, `3ala` 21, `men` 20, `laken` 20, `lazem` 18, `(` 17, `wmomken` 17, `kaman` 17, `bas` 17, `feh` 16, `be` 16
- **del**, most common Franco tokens: `1` 7, `4` 5, `3` 3, `10` 2, `6` 2, `9` 2, `balal` 1, `the` 1, `shakel` 1, `tab3an` 1, `:` 1, `elbeit` 1, `7` 1, `11` 1, `.` 1, `el3alam` 1, `kulu` 1, `3aref` 1, `18` 1, `zay` 1

## Tagger vs R2

Lines: tagger better 7,015, worse 4,757 (char errors won 20,711, lost 27,092).
Words where they choose differently (lines with matching word count): tagger right 6,927, R2 right 2,654, both wrong 6,092.
By kind of swap: different word / R2 right 2,364, different word / both wrong 5,981, different word / tagger right 6,427, same spelling key / R2 right 290, same spelling key / both wrong 111, same spelling key / tagger right 500.

Tagger wins most often (R2 word -> tagger word = gold): بعد -> بعض 202, بعض -> بعد 148, ، -> , 90, عشان -> لأن 56, إيه -> ايه 44, كانت -> كنت 44, بقت -> بقيت 41, آه -> أه 37, والله -> ولا 31, أحسن -> أفضل 29, لا -> لأ 27, عالم -> العالم 26

Tagger loses most often (R2 word = gold -> tagger word): إيه -> ايه 44, بعد -> بعض 27, الأكل -> الاكل 22, عشان -> لأن 19, انت -> إنت 16, في -> فيه 15, أحسن -> أفضل 14, ، -> , 12, آه -> أه 11, وإزاي -> وازاي 10, ليهم -> لهم 10, رأس -> راس 8

## (d) in detail: how much is the word-count mismatch itself?

**R2**: mismatched lines 6,666 (33.3% of lines, 48.3% of gold characters); CER inside them 10.33%, on matched lines 4.85%. (d) errors by alignment operation, in CER points: line > 80 words (not aligned) 1.73, 1-1 1.44, 1-2 0.93, 2-1 0.59, ins 0.01, del 0.00.

Most common 2-1 cases (two of our tokens = one gold word; X = any word longer than 3 letters):

- 774 `be` + X, e.g. `be nseb` -> بشكل نسبة (gold بنسبة)
- 761 `wel` + X, e.g. `wel shoroot` -> ، شروط (gold والشروط)
- 164 `ll` + X, e.g. `ll 7arb` -> لـ حرب (gold للحرب)
- 113 `,` + X, e.g. `, wkam` -> ، وكام (gold وكم)
- 68 `elly` + X, e.g. `elly fatet` -> اللي فاتت (gold السابقة)
- 65 `-` + X, e.g. `- 7ameyet` -> - حماية (gold حماية)
- 59 `en` + X, e.g. `en enheyaarat` -> إن انهيارات (gold انهيارات)
- 55 `fe` + X, e.g. `fe tool` -> في طول (gold بطول)
- 51 `new` + X, e.g. `new york` -> نيو نيويورك (gold نيويورك)
- 48 `fa` + X, e.g. `fa me7tag` -> ، محتاج (gold فمحتاج)
- 45 `k` + X, e.g. `k moslem` -> ك مسلم (gold كمسلم)
- 41 `,` + 00, e.g. `, 00` -> ، 000 (gold 000)
- 38 `.` + X, e.g. `. 3ashan` -> . عشان (gold عشان)
- 38 `men` + X, e.g. `men elmasaba2a` -> من المسابقة (gold المسابقة)
- 37 `da` + X, e.g. `da vinci` -> ده فينشي (gold دافنشي)
- 26 `3ala` + X, e.g. `3ala asas` -> على أساس (gold على)
- 24 `de` + X, e.g. `de mo2aqa` -> دي مؤقتة (gold مقدمة)
- 24 `3ashan` + X, e.g. `3ashan momken` -> عشان ممكن (gold لأنها)
- 24 `mn` + X, e.g. `mn homa` -> من هما (gold منهم)
- 24 `momken` + X, e.g. `momken tel2a` -> ممكن تلاقي (gold قد)

**tagger**: mismatched lines 6,666 (33.3% of lines, 48.3% of gold characters); CER inside them 11.06%, on matched lines 4.53%. (d) errors by alignment operation, in CER points: line > 80 words (not aligned) 1.93, 1-1 1.43, 1-2 1.01, 2-1 0.69, ins 0.01, del 0.00.

## CER by line length (Franco tokens), R2 vs tagger

| tokens | lines | share of gold chars | R2 CER | tagger CER |
|---|---|---|---|---|
| 0-9 | 4,113 | 3.3% | 8.57% | 8.25% |
| 10-19 | 3,496 | 7.0% | 7.47% | 7.16% |
| 20-39 | 5,453 | 23.5% | 6.76% | 6.57% |
| 40-79 | 5,724 | 46.1% | 6.84% | 6.99% |
| 80- | 1,147 | 20.1% | 9.69% | 10.67% |
