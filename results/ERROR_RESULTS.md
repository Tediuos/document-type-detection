# Error analysis results – Case Study 1 (Task 5)

Source: `notebooks/05_error_analysis.ipynb` (Colab A100, 2026-12-10). Tables: `tables/ea_*.csv`. Figures: `figures/ea_*.png`.
Test set: the same 1,192 pages. Main models: E6 (DiT, image) and F4 (stacking fusion).

## 0. Key messages
1. **Sanity checks all pass:** E6 46 errors, F4 39, fixed/broken 13/6, 22 pages wrong for all 5 image models; E6 re-inference = saved predictions on all 1,192 pages.
2. **Of the 22 pages no image model gets right, only 1 is a clear model error.** The other 21: Letter/Hand-Written rule (8), content ≠ label (5), related document (4), near-blank/unreadable (4).
3. **Largest confusion: Letter-Doc → Hand-Written** (8 E6 errors = 17%; 9 F4 errors = 23%).
4. **No shortcut found:** width, ink, border not linked to errors (|r| < 0.03); hiding borders or padding changes ≤ 0.3 points; strong blur costs 6.2 points → E6 reads the content.
5. **Robust to normal scan noise** (JPEG 30, noise, 50% downscale, ±2°); loses ~1 point at ±5° rotation, 25% downscale, light blur.
6. **Human review:** F4 threshold chosen on val → decides 92% of test pages at 98.5% accuracy; the 96 reviewed pages would be only 76% right.
7. **Labels limit the score:** ~8% doubtful labels ≈ 100 test pages, more than twice the errors; removing the 6 audited mislabelled pages → F4 97.0%.

## 1. Error locations (`ea_confusion_pairs.csv`, `ea_error_rate_by_subgroup.csv`)
- E6 top pairs: Letter→HW 8, AD→News 4, AD→HW 3, AD→Letter 3, Invoice→Letter 3, Invoice→News 3, News→AD 3.
- F4 top pairs: Letter→HW 9, AD→Letter 5, HW→Letter 4, AD→HW 3, Invoice→AD 3.

| Subgroup | Pages | E6 error % [95% CI] | F4 error % [95% CI] |
|---|---|---|---|
| all | 1,192 | 3.9 [2.9, 5.1] | 3.3 [2.4, 4.4] |
| AD | 195 | 5.6 [3.2, 9.8] | 5.6 [3.2, 9.8] |
| Hand-Written | 199 | 1.5 [0.5, 4.3] | 2.5 [1.1, 5.7] |
| Invoice-Doc | 201 | 5.0 [2.7, 8.9] | 3.5 [1.7, 7.0] |
| Letter-Doc | 199 | 5.5 [3.1, 9.6] | 5.0 [2.8, 9.0] |
| News-Article | 199 | 3.0 [1.4, 6.4] | 2.0 [0.8, 5.1] |
| Resume-Doc | 199 | 2.5 [1.1, 5.7] | 1.0 [0.3, 3.6] |
| OCR low / mid / high | 506 / 217 / 469 | 3.4 / 5.5 / 3.6 | 3.2 / 5.1 / 2.6 |
| width ≤ 754 / 755–762 / 763–777 / > 777 px | 562 / 128 / 282 / 220 | 2.1 / 5.5 / 6.0 / 4.5 | 2.3 / 5.5 / 4.3 / 3.2 |
| near-blank (lowest 5% ink or empty OCR) | 84 | 2.4 | 2.4 |
| empty OCR | 24 | 4.2 (1 page) | 8.3 (2 pages) |

No subgroup significantly worse. Width hint (2.1% vs 6.0%, non-overlapping CIs) = one comparison among many.

## 2. The 22 pages wrong for all 5 image models (E1–E4, E6), visual inspection (confirmed)
| Category | Count | idx |
|---|---|---|
| handwritten letter, label Letter-Doc | 3 | 7278, 7345, 7740 |
| handwritten note, label Letter-Doc | 3 | 6462, 6730, 6788 |
| typed letter, label Hand-Written | 2 | 3099, 3456 |
| content does not match label | 5 | 1825 (memo on ad scores, AD), 4533 (fax cover, Invoice), 7224 (financial report, Letter), 8778 (photocopy form, News), 11370 (grant review, Resume) |
| related to the class, ambiguous | 4 | 751 (handwritten note about an ad, AD), 1259 (promo order form, AD), 4617 (letter "RE: Invoice", Invoice), 4784 (acknowledgement receipt, Invoice) |
| near-blank or unreadable | 4 | 268 ("APPENDIX B"), 4353 (faded, stamp), 9326 (almost black), 10612 (letterhead + black boxes) |
| clear model error | 1 | 4869 (small receipt, taken for News) |

- Letter vs note rule used: letter = date, greeting, body, closing/signature; note = short lines, initials, no greeting.
- F4 fixes 4784 and 4869 (words say "receipt").
- Pages F4 breaks: 518, 973, 1297 (text-heavy adverts whose words read like letter/news), 2237 (fax with handwritten comments), 3626 and 7992 (audited label errors).

## 3. Shortcuts (`ea_shortcut_pointbiserial.csv`, `ea_shortcut_baseline.csv`)
- Point-biserial with E6 correctness: width r = −0.023 (p = 0.43), aspect −0.023 (0.43), ink 0.003 (0.91), border 0.007 (0.81); height = 1000 px on every page.
- Content-free baseline retrained on current train split: 65.4% (macro-F1 0.654; notebook 01: 65.2% on 1,195 pages).
- On E6's 46 errors: baseline right on 18; same wrong class as E6 on 11 (24%). Expected 3.2 (null 1, p = 0.0002) or 5.0 from the baseline's own (true, predicted) rates (null 2, Poisson-binomial p = 0.007) → misleading layout on some pages, not a learnt shortcut.

## 4. Robustness of E6 (`ea_robustness.csv`; clean re-inference 96.14%, 0 pages differ)
| Change | Accuracy % | Drop (points) | broken / fixed | McNemar p |
|---|---|---|---|---|
| crop 3% / 6% / 10% | 96.4 / 96.1 / 95.3 | −0.3 / 0.1 / 0.8 | 5/8, 8/7, 16/6 | 0.58 / 1.0 / 0.052 |
| outer 6% band white | 96.1 | 0.0 | 3/3 | 1.0 |
| pad to train median aspect (0.762) | 96.3 | −0.2 | 1/3 | 0.63 |
| blur σ 2 / σ 4 | 95.2 / 89.9 | 0.9 / 6.2 | 14/3, 80/6 | 0.013 / 1.3e-17 |
| downscale 50% / 25% | 96.1 / 95.5 | 0.1 / 0.7 | 1/0, 9/1 | 1.0 / 0.021 |
| rotate +2° / −2° | 95.9 / 96.5 | 0.3 / −0.3 | 8/5, 4/8 | 0.58 / 0.39 |
| rotate +5° / −5° | 95.1 / 95.3 | 1.1 / 0.8 | 19/6, 15/5 | 0.015 / 0.041 |
| JPEG quality 30 | 96.1 | 0.1 | 2/1 | 1.0 |
| Gaussian noise σ 10 | 96.6 | −0.4 | 1/6 | 0.13 |

Per class: blur σ 4 → Letter −11.1, Invoice −10.0, HW −7.5 points; crop 10% → News −4.0.

## 5. Label noise (`ea_label_noise_effect.csv`)
- Audited mislabelled pages in test: 1826, 3626, 6719, 6815, 7740, 7992 (971 is junk).
- (a) removed (1,186 pages): E6 45 errors (96.2%), F4 36 (97.0%).
- (b) 3626 → Letter-Doc, 7992 → Hand-Written: E6 48 errors (96.0%), F4 37 (96.9%) → fusion matches the content, E6 the wrong label.
- 1826, 6719, 6815: all models agree with the dataset label (same convention as the annotators); 7740 ambiguous. Kept as labelled.

## 6. Confidence (`ea_calibration_summary.csv`, `ea_selective_*.csv`)
| Model | Accuracy | Mean confidence | ECE (15 bins) |
|---|---|---|---|
| E6 | 0.961 | 0.898 | 0.072 (under-confident; label smoothing; 1,073 pages at 0.87–0.93 conf., 98.5% right) |
| T4 | 0.895 | 0.878 | 0.055 |
| F4 | 0.967 | 0.969 | 0.011 |

Accuracy at coverage 100 / 98 / 95 / 90 / 80%: E6 96.1 / 97.3 / 98.1 / 98.7 / 99.3; F4 96.7 / 97.7 / 98.4 / 98.9 / 99.4; T4 89.5 / 90.7 / 91.7 / 94.2 / 97.7.

Threshold chosen on val (lowest with val accuracy ≥ 99%), applied to test:
| Model | Threshold | Test pages decided | Accuracy [95% CI] | Errors kept | Reviewed pages, model accuracy on them |
|---|---|---|---|---|---|
| E6 | 0.858 | 1,098 (92.1%) | 98.4% [97.4, 99.0] | 18 (15 are hard pages) | 94, 70.2% |
| F4 | 0.915 | 1,096 (91.9%) | 98.5% [97.6, 99.1] | 16 (13 are hard pages) | 96, 76.0% |
| T4 | 0.931 | 721 (60.5%) | 99.0% [98.0, 99.5] | 7 | 471, 75.0% |

Caveat: E6/T4 val probabilities come from checkpoints chosen on val → val threshold slightly optimistic.

## 7. Improvement proposals (with evidence)
1. Human review of low-confidence pages: 92% automatic at 98.5% (no retraining).
2. Temperature scaling of E6: ECE 0.072 from label smoothing; accuracy unchanged.
3. Explicit rule for handwritten letters/notes (Letter + typed/handwritten attribute): largest confusion, 8 of 22 hard pages.
4. Label cleaning (review confident model–label disagreements): ~8% doubtful labels; 13 of F4's 16 confident errors are hard pages.
5. Handwriting OCR (TrOCR) for the text branch: fusion loses 2 HW pages; Tesseract fails on handwriting.
6. Layout-aware model (LayoutLMv3): fusion breaks text-heavy adverts 518, 973, 1297.
7. Reject option for blank/unreadable pages: 4 of 22 hard pages.
8. Deskew + blur/rotation augmentation: −1.1 points at 5°, −6.2 at strong blur.

## 8. Report
Section 6 written: `report_part4_errors.pdf` (Figures 16–18, Tables 17–19).
