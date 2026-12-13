# Multimodal fusion results – Case Study 1 (Task 4)

Source: `notebooks/04_fusion.ipynb` (Colab CPU, 2026-12-10). Tables: `tables/fusion_results.csv`, `tables/fusion_changes.csv`. Predictions: `preds/F*_val.csv`, `preds/F*_test.csv`. Parameters: `models/fusion_params.json`, `models/F4_stacker.joblib`.
Test set: the same 1,192 pages as Tasks 2–3.

## 0. Key messages
1. **Best fusion (F4 stacking, chosen by cross-validated val macro-F1): 96.7% [95.6, 97.7]** vs 96.1% for the image model alone → errors 46 → 39.
2. **Not significant** (McNemar p = 0.17); all fusions land at 96.2–96.7%, inside E6's CI. Text helps a little; the image model carries most of the signal.
3. Stacking recovers **7 of the 16 pages** between E6 (46 errors) and the E6-or-RoBERTa oracle (30 errors).
4. **The image model must dominate:** val macro-F1 is flat for w = 0.55–1 and drops below 0.5.
5. **Clean pipeline F5 (ImageNet ConvNeXt + RoBERTa) = 96.2%**: +1.0 point over ConvNeXt alone, same level as DiT alone → text can replace document pretraining.
6. 2 of F4's 6 "broken" pages are audited label errors (3626, 7992) where fusion matches the page content.
7. Letter → Hand-Written (handwritten letters) stays the main confusion (9 pages): a labelling convention neither modality can resolve.

## 1. Protocol
- Inputs: saved val/test probabilities of E6, E2, T2, T4 + OCR statistics (mean confidence, log word count, low-confidence share, is_empty).
- Every method fitted on **val pages only**; scored by **5-fold stratified CV on val** (same folds, seed 42): parameters chosen on 4 folds, macro-F1 on the 5th. Best CV score → selected; refit on all val; evaluated once on test.
- Methods: F1 weighted average (E6 + T4 or T2, w grid 0–1 step 0.05); F2 text ensemble a·T2 + (1−a)·T4 then fused with E6; F3 = F2 with one w per OCR-confidence group (low < 55 incl. empty, mid 55–70, high ≥ 70); F4 logistic-regression stacking on log-probabilities of E6, T2, T4 + 4 OCR stats (C grid 0.01–10); F5 = F1 with E2 instead of E6.

## 2. Results (test)

| Method | Parameters | CV val macro-F1 (± s.d.) | Test accuracy [95% CI] | Macro P / R / F1 | Fixed / broken vs E6 | McNemar p vs E6 |
|---|---|---|---|---|---|---|
| E6 image alone | — | 0.967 ± 0.008 | 96.1% [95.0, 97.2] | 0.962 / 0.961 / 0.961 | — | — |
| T2 text alone | — | 0.886 ± 0.016 | 89.5% [87.8, 91.3] | 0.901 / 0.895 / 0.896 | 17 / 96 | 1.5e-14 |
| T4 text alone | — | 0.893 ± 0.025 | 89.5% [87.8, 91.3] | 0.896 / 0.895 / 0.895 | 16 / 95 | 7.5e-15 |
| F1 E6+T4 | w = 0.65 | 0.963 ± 0.008 | 96.6% [95.6, 97.7] | 0.967 / 0.966 / 0.966 | 8 / 2 | 0.11 |
| F1 E6+T2 | w = 0.5 | 0.968 ± 0.009 | 96.4% [95.3, 97.5] | 0.964 / 0.964 / 0.964 | 12 / 9 | 0.66 |
| F2 E6+(T2+T4) | w = 0.5, a = 0.7 | 0.967 ± 0.010 | 96.6% [95.6, 97.7] | 0.967 / 0.966 / 0.966 | 12 / 6 | 0.24 |
| F3 w per OCR group | a = 0.7, w = 0.60 / 0.55 / 0.50 | 0.965 ± 0.008 | 96.6% [95.5, 97.6] | 0.966 / 0.966 / 0.966 | 9 / 4 | 0.27 |
| **F4 stacking (selected)** | C = 0.1 | **0.969 ± 0.010** | **96.7% [95.6, 97.7]** | 0.968 / 0.967 / 0.967 | 13 / 6 | 0.17 |
| F5 E2+T4 (clean) | w = 0.65 | 0.959 ± 0.004 | 96.2% [95.1, 97.3] | 0.962 / 0.962 / 0.962 | 17 / 16 | 1.00 |

CV ranking: F4 > F1_T2 > F2 > E6 > F3 > F1_T4 > F5 > T4 > T2 (differences within ±0.01).

## 3. What F4 changes (vs E6)

| Group | Pages | E6 errors | F4 errors | Fixed | Broken |
|---|---|---|---|---|---|
| AD | 195 | 11 | 11 | 3 | 3 |
| Hand-Written | 199 | 3 | 5 | 0 | 2 |
| Invoice-Doc | 201 | 10 | 7 | 3 | 0 |
| Letter-Doc | 199 | 11 | 10 | 2 | 1 |
| News-Article | 199 | 6 | 4 | 2 | 0 |
| Resume-Doc | 199 | 5 | 2 | 3 | 0 |
| OCR low | 506 | 17 | 16 | 2 | 1 |
| OCR mid | 217 | 12 | 11 | 3 | 2 |
| OCR high | 469 | 17 | 12 | 8 | 3 |
| **All** | 1,192 | 46 | 39 | 13 | 6 |

- Fixed pages (shown): 1508, 1672, 1924 (AD), 4604, 4784, 4869 (Invoice), 6106, 6525 (Letter), 8554, 9426 (News), + 3 Resume pages (not shown in the output).
- Hard pages (wrong for all 5 image models) fixed: **4784** (acknowledgement receipt) and **4869** (receipt form), both Invoice-Doc taken for News by the image models.
- Broken pages include **3626** (typed note labelled Hand-Written → F4 Letter) and **7992** (handwritten title page labelled Letter → F4 Hand-Written): both flagged as mislabelled in the EDA audit → fusion agrees with the content.
- Most of the net gain (+5 of +7) is on pages with confident OCR.
- F4 confusion matrix: Letter → Hand-Written 9 (E6: 8); Invoice correct 194 (E6: 191); News 195 (E6: 193); Resume 197 (E6: 194).

## 4. Figures
- `figures/fusion_F1_cv_macro_f1_vs_w.png`: CV val macro-F1 vs w (F1 with T4 and T2).
- `figures/fusion_confusion_F4.png`: F4 test confusion matrix.

## 5. Caveats
- Gains not significant; method ranking within CV spread.
- Val predictions are slightly optimistic (best epoch / C chosen on val), which may bias fusion weights towards the image model.
- Single seed per model.
