# OCR + text classification results – Case Study 1 (Task 3, CPU session)

Source: `notebooks/03_ocr_text.ipynb`, session 1 on 2026-12-09/10, Colab CPU High-RAM (8 cores, no GPU).
Tables: `MyDrive/case1/tables/text_results.csv`. OCR: `MyDrive/case1/ocr/ocr_text.parquet`. Predictions: `preds/T1..T3_val.csv`, `preds/T1..T3_test.csv`.
Test set: the same 1,192 pages as the image models (split.json minus junk idx 971, 1060, 1085).
**Still pending:** T4 (fine-tuned RoBERTa, GPU session 2) and the optional wider C grid.

---

## 0. Key messages

1. The best text-only models reach **88.7–89.5%** test accuracy: far above the content-free baseline (65.2%), but **significantly below the image model** (E6, 96.1%; McNemar p < 10⁻¹⁴).
2. **Character n-grams beat word n-grams** (89.5% vs 85.2%): they tolerate OCR spelling errors.
3. Text beats image on **one class only: Resume-Doc** (F1 0.992 vs 0.987). It is weakest on **AD** and **Hand-Written** (−0.14 F1 vs image).
4. **Text accuracy follows OCR quality** (~75% on pages with no text, ~96% at confidence 70–85); the image model stays at ~95% whatever the OCR quality.
5. **Fusion ceiling:** 18 test pages are right only with text, 107 only with image → an oracle combining both would reach **97.7%** (+1.5 points over E6).
6. The model's top words are clear and interpretable — and for Hand-Written they are **OCR garbage** ("ee", "ae", "fe"): the text model recognises handwriting by the noise Tesseract produces on it.
7. "memorandum" is a top word for **Letter-Doc**: memos are labelled Letter in this dataset (confirms the EDA label audit).

---

## 1. OCR run

| Item | Value |
|---|---|
| Engine | Tesseract 5 (`image_to_data`, `--oem 1 --psm 3`), English |
| Input | `viridis_to_gray` at full resolution, 2× Lanczos upscale (choice from the EDA ablation) |
| Pages | 11,945 (all kept pages: train + val + test) |
| Parallelism | 8 worker processes, 1 Tesseract thread each, chunks of 500 pages saved to Drive (resumable) |
| Speed | first chunk: 500 pages in 2.1 min; projected total ~50 min. Speed falls on text-dense classes (Letter, News, Resume): average 4.8 pages/s at the start, 2.8 pages/s at 58% |
| Stored per page | text, word count, mean word confidence, share of words with confidence < 50, seconds |

Test pages by OCR mean word confidence: empty 24 · < 40: 299 · 40–55: 183 · 55–70: 217 · 70–85: 304 · ≥ 85: 165.

---

## 2. Text classifiers

All vectorizers, scalers and models fitted on the **train pages only**; C chosen on **val macro-F1**; test evaluated once.

| Model | Features | Number of features |
|---|---|---|
| T1 | TF-IDF word 1–2 grams (min_df 2, sublinear tf, lowercase) | 179,219 |
| T2 | TF-IDF char_wb 3–5 grams (min_df 2, sublinear tf, lowercase) | 497,966 |
| T3 | T1 + T2 + 4 OCR statistics (log word count, mean confidence, low-confidence share, is_empty; standardized) | 677,189 |

Classifier: LogisticRegression (max_iter 2000). All fits converged.

### 2.1 Validation curves (macro-F1)

| C | T1 | T2 | T3 |
|---|---|---|---|
| 0.1 | 0.7872 | 0.7928 | 0.7858 |
| 1 | 0.8339 | 0.8529 | 0.8632 |
| 10 | 0.8457 | 0.8774 | 0.8838 |
| **100 (chosen)** | **0.8488** | **0.8865** | **0.8871** |

- The best C is at the **edge of the grid** for all three → standard practice is to extend the grid (e.g. 300, 1000). Gains from 10 → 100 are already small (+0.3, +0.9, +0.3 points), so a further gain is likely below 1 point.
- Fit time at the chosen C: T1 0.6 min, T2 2.3 min, T3 11.3 min (CPU). Grid wall time for T3: 10.8 min.

### 2.2 Model selection
- By val macro-F1: **T3 (0.8871)** ≈ T2 (0.8865) > T1 (0.8488). T3 is the selected text model.
- On test, T2 is slightly better (89.5% vs 88.7%) — we keep T3, because choosing by test would bias the result.

---

## 3. Test results

| Model | Modality | Val macro-F1 | Test accuracy [95% CI] | Test macro-F1 [95% CI] | Macro P / R | McNemar p vs E6 | Fit (min) | ms/page* |
|---|---|---|---|---|---|---|---|---|
| Content-free baseline | page statistics | — | 65.2% | 0.652 | — | — | — | — |
| T1 TF-IDF words | text (OCR) | 0.849 | 85.2% [83.1, 87.3] | 0.854 [0.832, 0.874] | 0.862 / 0.852 | 7.5e-29 | 0.6 | 0.36 |
| T2 TF-IDF chars | text (OCR) | 0.887 | **89.5% [87.8, 91.3]** | **0.896 [0.879, 0.913]** | 0.901 / 0.895 | 1.5e-14 | 2.3 | 2.06 |
| **T3 words + chars + OCR stats (selected)** | text (OCR) | **0.887** | 88.7% [86.8, 90.5] | 0.888 [0.869, 0.906] | 0.891 / 0.887 | 1.3e-16 | 11.3 | 2.43 |
| E2 ConvNeXt-Tiny 384 | image | 0.954 | 95.2% [94.0, 96.4] | 0.952 [0.940, 0.964] | 0.952 / 0.952 | 0.13 | 3.3 (GPU) | 0.53 (GPU) |
| E6 DiT-base (image main) | image | 0.967 | 96.1% [95.0, 97.2] | 0.961 [0.949, 0.972] | 0.962 / 0.961 | — | 5.1 (GPU) | 0.38 (GPU) |

*Text ms/page = features + prediction on CPU, **OCR excluded**.

McNemar discordant pages (main E6 vs other): T1 143 / 13 · T2 96 / 17 · T3 107 / 18 · E2 27 / 16.

### 3.1 Per-class F1 (test)

| Class | T1 | T2 | T3 | E6 (image) | E2 (image) | T3 − E6 |
|---|---|---|---|---|---|---|
| AD | 0.754 | 0.820 | 0.806 | 0.951 | 0.944 | −0.145 |
| Hand-Written | 0.747 | 0.835 | 0.824 | 0.961 | 0.960 | −0.136 |
| Invoice-Doc | 0.862 | 0.909 | 0.898 | 0.960 | 0.945 | −0.062 |
| Letter-Doc | 0.897 | 0.909 | 0.902 | 0.947 | 0.918 | −0.045 |
| News-Article | 0.875 | 0.908 | 0.903 | 0.963 | 0.962 | −0.059 |
| Resume-Doc | 0.987 | 0.992 | 0.992 | 0.987 | 0.985 | **+0.005** |

Precision / recall (test):

| Class | T1 P | T1 R | T2 P | T2 R |
|---|---|---|---|---|
| AD | 0.819 | 0.697 | 0.860 | 0.785 |
| Hand-Written | **0.664** | 0.854 | 0.758 | 0.930 |
| Invoice-Doc | 0.885 | 0.841 | 0.923 | 0.896 |
| Letter-Doc | 0.921 | 0.874 | 0.941 | 0.879 |
| News-Article | 0.887 | 0.864 | 0.927 | 0.889 |
| Resume-Doc | 0.995 | 0.980 | 0.995 | 0.990 |

### 3.2 Confusion matrices (test; rows = true, columns = predicted)

**T3 (selected)**

| | AD | HW | Inv | Let | News | Res |
|---|---|---|---|---|---|---|
| AD | 160 | 22 | 2 | 4 | 6 | 1 |
| Hand-Written | 17 | 176 | 1 | 3 | 2 | 0 |
| Invoice-Doc | 7 | 12 | 176 | 6 | 0 | 0 |
| Letter-Doc | 6 | 8 | 8 | 175 | 2 | 0 |
| News-Article | 12 | 10 | 3 | 1 | 173 | 0 |
| Resume-Doc | 0 | 0 | 1 | 0 | 1 | 197 |

**T2**

| | AD | HW | Inv | Let | News | Res |
|---|---|---|---|---|---|---|
| AD | 153 | 27 | 2 | 4 | 8 | 1 |
| Hand-Written | 9 | 185 | 2 | 1 | 2 | 0 |
| Invoice-Doc | 2 | 14 | 180 | 5 | 0 | 0 |
| Letter-Doc | 4 | 10 | 7 | 175 | 3 | 0 |
| News-Article | 10 | 8 | 3 | 1 | 177 | 0 |
| Resume-Doc | 0 | 0 | 1 | 0 | 1 | 197 |

**T1**

| | AD | HW | Inv | Let | News | Res |
|---|---|---|---|---|---|---|
| AD | 136 | 37 | 6 | 5 | 10 | 1 |
| Hand-Written | 18 | 170 | 3 | 2 | 6 | 0 |
| Invoice-Doc | 4 | 22 | 169 | 6 | 0 | 0 |
| Letter-Doc | 3 | 9 | 9 | 174 | 4 | 0 |
| News-Article | 5 | 17 | 3 | 2 | 172 | 0 |
| Resume-Doc | 0 | 1 | 1 | 0 | 2 | 195 |

**Reading:**
- **Hand-Written is an attractor** for pages with poor OCR text: T1 sends 256 pages there (precision 0.66). Character n-grams and OCR statistics reduce this (T2 244, T3 228 predicted Hand-Written).
- **AD ↔ Hand-Written** is the largest text confusion (adverts have little and noisy text).
- News pages also leak to AD (10–12): both are dense, picture-heavy, with short OCR fragments.
- Resume-Doc is almost perfect for every text model.

---

## 4. Text vs image

### 4.1 Complementarity on test (E6 image vs T3 text)

| True class | Pages | Both right | Only image right | Only text right | Both wrong | Image acc. | Text acc. | Oracle acc. |
|---|---|---|---|---|---|---|---|---|
| **All** | 1,192 | 1,039 | **107** | **18** | 28 | 96.1% | 88.7% | **97.7%** |
| AD | 195 | 152 | 32 | **8** | 3 | 94.4% | 82.1% | 98.5% |
| Hand-Written | 199 | 176 | 20 | 0 | 3 | 98.5% | 88.4% | 98.5% |
| Invoice-Doc | 201 | 172 | 19 | 4 | 6 | 95.0% | 87.6% | 97.0% |
| Letter-Doc | 199 | 173 | 15 | 2 | 9 | 94.5% | 87.9% | 95.5% |
| News-Article | 199 | 172 | 21 | 1 | 5 | 97.0% | 86.9% | 97.5% |
| Resume-Doc | 199 | 194 | 0 | 3 | 2 | 97.5% | 99.0% | 99.0% |

- **Fusion ceiling: 97.7%** (+1.5 points over E6). A real fusion will capture part of it.
- Most text-only wins are on **AD (8)** and **Invoice (4)**.
- 28 pages are wrong for both: overlaps with the 22 "all image models wrong" pages (label errors, ambiguous handwritten letters).

### 4.2 Accuracy by OCR confidence (test; values read from the figure, approximate)

| OCR mean confidence | Pages | E6 image | T3 text |
|---|---|---|---|
| empty | 24 | ~95% | ~75% |
| < 40 | 299 | ~95% | ~81% |
| 40–55 | 183 | ~98% | ~84% |
| 55–70 | 217 | ~94% | ~90% |
| 70–85 | 304 | ~96% | ~96% |
| ≥ 85 | 165 | ~95% | ~91% |

- Text accuracy rises with OCR quality and **matches the image model only on well-read pages (70–85)**.
- The image model is stable across OCR quality → it does not depend on readable text (consistent with 224 px ≈ 384 px in Task 2).
- Fusion should therefore trust text more when OCR confidence is high (a possible confidence-weighted fusion).

---

## 5. Interpretability: top T1 word n-grams per class (coefficient)

| Rank | AD | Hand-Written | Invoice-Doc | Letter-Doc | News-Article | Resume-Doc |
|---|---|---|---|---|---|---|
| 1 | camels (10.2) | ee (7.7) | invoice (15.0) | dear (13.3) | said (13.3) | university (14.6) |
| 2 | taste (9.2) | ae (6.8) | 00 (13.4) | mr (12.6) | news (6.2) | university of (9.3) |
| 3 | cigarette (7.8) | fe (6.1) | on (8.2) | sincerely (7.8) | smoking (6.2) | assistant (8.1) |
| 4 | surgeon (7.6) | received (5.9) | inc (8.1) | you (7.7) | he (6.1) | present (8.1) |
| 5 | warning (6.9) | lo (5.5) | 999 (7.6) | yours (7.2) | that (6.0) | of (8.0) |
| 6 | camel (6.4) | nn (5.1) | york (7.4) | this (6.2) | cancer (5.8) | professor (8.0) |
| 7 | size (5.8) | ke (5.0) | amount (7.3) | to (6.0) | morris (5.6) | research (8.0) |
| 8 | your (5.6) | fo (5.0) | payment (7.1) | from (6.0) | who (5.6) | fellow (6.9) |
| 9 | extra (5.3) | fee (4.6) | no (7.0) | **memorandum** (5.7) | times (5.4) | and (6.8) |
| 10 | insertion order (5.3) | send (4.6) | account (6.8) | product (5.7) | aq (5.4) | medicine (6.6) |
| 11 | mather (5.3) | subject (4.6) | ol (6.7) | of the (5.6) | jo (5.4) | publications (6.4) |
| 12 | insertion (5.2) | pslts (4.5) | voucher (6.3) | cc (5.5) | hi (5.3) | associate (6.2) |
| 13 | you (5.2) | wi nn (4.5) | total (6.2) | our (5.5) | it (5.3) | biology (6.1) |
| 14 | the (5.1) | le (4.5) | net (5.9) | attached (5.4) | philip (5.1) | medical (6.1) |
| 15 | america (5.0) | fr (4.4) | tax (5.9) | will (5.4) | nits (5.1) | professional (6.0) |

- **Invoice, Letter, News, Resume:** the vocabulary a human would use (invoice/amount/total; dear/sincerely; said/news; university/professor).
- **AD:** brand and tobacco-advert language ("camels", "taste", "surgeon general's warning") plus "insertion order" (advertising paperwork, a hint of label mixing).
- **Hand-Written:** OCR garbage fragments ("ee", "ae", "fe", "nn", "pslts") → handwriting is recognised by the **noise pattern** of Tesseract, not by meaning.
- **Letter-Doc:** "memorandum", "cc", "attached" → memos are part of the Letter class (RVL-CDIP convention, see EDA label audit).
- **News:** "said" (reported speech), and the tobacco-litigation topic (smoking, cancer, Morris, Philip).

---

## 6. Implications

| Next step | Implication |
|---|---|
| T4 RoBERTa (GPU) | Main chance to raise text accuracy; compare to T3 on val. Expect the same weak classes (AD, Hand-Written) because they depend on OCR quality. |
| Optional C grid | Extend to C = 300, 1000 (best C at the grid edge); expected gain < 1 point. |
| Task 4 fusion | Ceiling 97.7%. Start with late fusion (weighted average of E6 and best text probabilities, weight tuned on val); try a confidence-aware weight (trust text more when OCR confidence is high). |
| Task 5 errors | 28 pages wrong for both modalities; check overlap with the 22 hard image pages; Hand-Written "attractor" for unreadable pages. |
| Report | Text alone: 88.7% (selected T3), significantly below image; text wins only on Resume; top-word table as an interpretability figure. |

---

## 7. Caveats
- One seed and one split; T2 vs T3 differences (≤ 0.8 points) are within the confidence intervals.
- Accuracy-by-confidence values in 4.2 are read from the figure (approximate); exact values are in the notebook output.
- OCR is English only; text inside pictures and handwriting is mostly misread.

---

## 8. Update: T4 RoBERTa (GPU session 2, Tesla T4)

| Model | Val macro-F1 | Test accuracy [95% CI] | Test macro-F1 [95% CI] | McNemar p vs E6 | Fit | ms/page |
|---|---|---|---|---|---|---|
| **T4 roberta-base fine-tuned (selected text model)** | **0.893** | 89.5% [87.8, 91.3] | 0.895 [0.877, 0.912] | 7.5e-15 | 18.2 min (Tesla T4) | 7.85 (GPU) |

- T4 has the best val macro-F1 → **selected text model** (replaces T3).
- On test it **equals T2** (TF-IDF characters, 89.5%), which trains 8× faster on CPU → T2 is the better production trade-off.
- Likely reasons: noisy OCR text vs clean pretraining text; keyword-driven classes; 512-token truncation.

Per-class test F1:

| Class | T2 | T3 | T4 | E6 |
|---|---|---|---|---|
| AD | 0.820 | 0.806 | 0.808 | 0.951 |
| Hand-Written | 0.835 | 0.824 | **0.853** | 0.961 |
| Invoice-Doc | 0.909 | 0.898 | 0.901 | 0.960 |
| Letter-Doc | 0.909 | 0.902 | **0.922** | 0.947 |
| News-Article | 0.908 | 0.903 | 0.899 | 0.963 |
| Resume-Doc | **0.992** | **0.992** | 0.987 | 0.987 |

Complementarity with E6 (test):

| Text model | Both right | Only image | Only text | Both wrong | Oracle |
|---|---|---|---|---|---|
| T2 | 1,050 | 96 | 17 | 29 | 97.6% |
| T3 | 1,039 | 107 | 18 | 28 | 97.7% |
| T4 | 1,051 | 95 | 16 | 30 | 97.5% |

- T2 and T4: 125 errors each, only **79 shared** → oracle T2-or-T4 = **93.4%** (vs 89.5% each). Averaging the text models before fusing with the image may help.
