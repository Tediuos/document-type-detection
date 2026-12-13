# Image classification results – Case Study 1 (Task 2)

Source: `notebooks/02_image_model.ipynb`, run on 2026-12-09, NVIDIA A100-SXM4-80GB.
Tables: `MyDrive/case1/tables/image_results.csv`, `image_runs.csv`. Predictions: `preds/<exp>_val.csv`, `preds/<exp>_test.csv`.
Test set: 1,192 pages (split.json minus junk idx 971, 1060, 1085). All numbers below are on this test set unless marked "val".

---

## 0. Key messages 

1. Every fine-tuned model reaches **93.7–96.1%** test accuracy, about **30 points above the content-free baseline (65.2%)**.
2. **Main model: DiT-base (self-supervised on documents, fine-tuned): 96.1% [95.0, 97.2]**, chosen by validation macro-F1 (0.967).
3. DiT is **not significantly better** than ConvNeXt-Tiny with ImageNet pretraining (95.2%, McNemar p = 0.13).
4. **DiT fine-tuned on RVL-CDIP, with zero training on our data, scores 98.5%**: higher than every model we trained. This is a second, independent proof that it memorised our pages.
5. **224 px works as well as 384 px** (95.1% vs 95.2%): the models classify from layout, not by reading text.
6. Models learn **RVL-CDIP's labelling conventions**, questionable ones included. Of the 22 test pages that all five models get wrong, most have a doubtful label.
7. Cheap: **3–5 minutes of training** per model on one A100, **under 0.6 ms per page** at inference.

---

## 1. Setup (common to all trained models)

- Input: `viridis_to_gray` page, copied to 3 channels, resized to a fixed size without padding (page width removed as a feature).
- Normalisation: each checkpoint's own mean/std (timm data config; DiT image processor).
- Augmentation (train only): random resized crop (scale 0.85–1, ratio kept), rotation ±3°, brightness/contrast ±20%. No flips.
- Training: full fine-tuning, AdamW, weight decay 0.05 (none on biases/norms), cosine schedule with 1 warm-up epoch, batch 32, bf16, label smoothing 0.1. Best epoch by val macro-F1.
- DiT (E6): layer-wise lr decay 0.75 (standard BEiT recipe, 14 levels), drop path 0.1, 15 epochs.
- Model selection: on validation macro-F1 only. Test reported once.
- Statistics: 95% bootstrap intervals (1,000 resamples, seed 42); exact McNemar test against the main model.

---

## 2. Main results

| Exp | Model | Input | Params | Pretraining | Train min | Best epoch | ms/page | Val macro-F1 | Test accuracy [95% CI] | Test macro-F1 [95% CI] | McNemar p vs E6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | Content-free baseline (9 page statistics) | — | — | none | — | — | — | — | 65.2% | 0.652 | — |
| E1 | ConvNeXt-Tiny | 224×168 | 27.8M | ImageNet | 2.6 | 8/10 | 0.27 | 0.948 | 95.1% [93.9, 96.3] | 0.951 [0.938, 0.963] | 0.10 |
| E2 | ConvNeXt-Tiny | 384×288 | 27.8M | ImageNet | 3.3 | 9/10 | 0.53 | 0.954 | 95.2% [94.0, 96.4] | 0.952 [0.940, 0.964] | 0.13 |
| E3 | ResNet-50 | 384×288 | 23.5M | ImageNet | 3.1 | 10/10 | 0.34 | 0.956 | 93.7% [92.4, 95.1] | 0.937 [0.923, 0.951] | **0.0002** |
| E4 | ViT-Small/16 | 384×288 | 21.8M | ImageNet | 3.0 | 8/10 | 0.27 | 0.954 | 94.8% [93.4, 96.0] | 0.948 [0.934, 0.960] | **0.03** |
| **E6** | **DiT-base, fine-tuned (main)** | 224×224 | 85.8M | IIT-CDIP, no labels | 5.1 | 12/15 | 0.38 | **0.967** | **96.1% [95.0, 97.2]** | **0.961 [0.949, 0.972]** | — |
| E5 | DiT-base fine-tuned on RVL-CDIP, zero-shot | 224×224 | 85.8M | RVL-CDIP **labels** | 0 | — | 0.38 | 0.991 | 98.5% [97.7, 99.2] | 0.985 [0.977, 0.992] | 7.7e-7 |

E5 is a **contaminated reference**, not a candidate: it was trained on RVL-CDIP's training split, which contains our pages.

Macro precision / recall (test): E1 0.951/0.951 · E2 0.952/0.952 · E3 0.937/0.937 · E4 0.948/0.948 · E5 0.985/0.985 · E6 0.962/0.961.

---

## 3. Findings

### 3.1 Content matters, not just scan statistics
- All trained models beat the content-free baseline by 28.5 to 30.9 points.

### 3.2 Document pretraining helps a little, not significantly
- E6 (documents, no labels) vs E2 (ImageNet): +0.9 points accuracy, McNemar p = 0.13.
- With 1,192 test pages, a difference of this size cannot be separated from noise.
- Report wording: "DiT is the best clean model, but its advantage over ConvNeXt-Tiny is not significant."
- Disclosure: DiT's pretraining archive (IIT-CDIP) contains RVL-CDIP and therefore probably our images, never their labels.

### 3.3 Architecture matters
- Modern architectures beat the classic CNN: ResNet-50 is significantly worse than DiT (p = 0.0002); ViT-Small slightly worse (p = 0.03).
- ConvNeXt-Tiny and ViT-Small are within 0.4 points of each other.
- ResNet-50 had its best epoch at 10/10: it may still have been improving.

### 3.4 Resolution does not matter (contradicts the EDA expectation)
- ConvNeXt at 224×168 (95.1%) ≈ at 384×288 (95.2%).
- At 224 px, body text is unreadable (EDA), so the models decide from **layout** (columns, blocks, pictures, tables, handwriting texture).
- Consequence for Task 3/4: OCR text is a different signal from what the image models use → fusion has room to help.

### 3.5 Contamination test (E5)
- Zero training on our data, yet **98.5%**: 2.4 points above our best trained model and above every confidence interval of the clean models.
- Unrestricted view (argmax over all 16 RVL classes), test set:

| Our label | → mapped class | → other RVL classes |
|---|---|---|
| AD (195) | 189 advertisement (+2 handwritten, 2 letter, 1 news) | 1 presentation |
| Hand-Written (199) | 196 handwritten (+1 advertisement) | 1 file folder, 1 form |
| Invoice-Doc (201) | 194 invoice (+1 advertisement, 2 letter) | 3 form, 1 scientific report |
| Letter-Doc (199) | 192 letter (+3 handwritten) | 1 budget, 1 memo, 2 questionnaire |
| News-Article (199) | 190 news article | 4 presentation, 2 questionnaire, 1 file folder, 1 scientific publication |
| Resume-Doc (199) | 198 resume | 1 memo |

- Unrestricted accuracy: 1,159 / 1,192 = **97.2%**; only **20 pages (1.7%)** go to one of the 10 classes outside our task.
- It almost never predicts "memo", even for the interoffice memos labelled Letter-Doc in our audit: it reproduces the labels it was trained on.

### 3.6 Per-class F1 (test)

| Class | E1 | E2 | E3 | E4 | E5 | E6 |
|---|---|---|---|---|---|---|
| AD | 0.939 | 0.944 | 0.934 | **0.962** | 0.982 | 0.951 |
| Hand-Written | 0.945 | 0.960 | 0.944 | 0.948 | 0.985 | **0.961** |
| Invoice-Doc | 0.945 | 0.945 | 0.928 | 0.937 | 0.987 | **0.960** |
| Letter-Doc | **0.940** | 0.918 | 0.908 | 0.913 | 0.975 | **0.947** |
| News-Article | 0.957 | 0.962 | 0.939 | 0.960 | 0.990 | **0.963** |
| Resume-Doc | 0.982 | 0.985 | 0.970 | 0.967 | 0.990 | **0.987** |

- **Letter-Doc is the hardest class** for every clean model (0.908–0.947).
- **Resume-Doc is the easiest** (0.967–0.987): strong layout (left-aligned dates, sections).
- ViT-Small is the best on AD (0.962): global attention may help with full-page adverts.

### 3.7 Main model confusion matrix (E6, test; rows = true, columns = predicted)

| | AD | Hand-Written | Invoice | Letter | News | Resume |
|---|---|---|---|---|---|---|
| **AD** | 184 | 3 | 1 | 3 | 4 | 0 |
| **Hand-Written** | 1 | 196 | 0 | 2 | 0 | 0 |
| **Invoice-Doc** | 2 | 2 | 191 | 3 | 3 | 0 |
| **Letter-Doc** | 1 | **8** | 2 | 188 | 0 | 0 |
| **News-Article** | 3 | 0 | 2 | 1 | 193 | 0 |
| **Resume-Doc** | 1 | 0 | 1 | 1 | 2 | 194 |

- 46 errors out of 1,192.
- Largest confusion: **Letter → Hand-Written (8)**: handwritten letters fit both classes.
- Next: AD → News (4), AD → Letter (3), AD → Hand-Written (3), Invoice → Letter (3), Invoice → News (3).

### 3.8 The models learn RVL-CDIP's conventions
Pages flagged as mislabelled in the EDA audit, and E6's prediction:

| idx | Audit note | Label | E6 prediction |
|---|---|---|---|
| 1826 | press-text page | AD | AD |
| 3626 | short typed note | Hand-Written | Hand-Written |
| 6719 | interoffice memo | Letter-Doc | Letter-Doc (0.91) |
| 6815 | interoffice memo | Letter-Doc | Letter-Doc (0.91) |
| 7740 | handwritten letter | Letter-Doc | **Hand-Written (0.89)** |
| 7992 | handwritten title page | Letter-Doc | Letter-Doc |

- 5 of 6 are predicted with the doubtful label: the model has learned the dataset's conventions (e.g. "memo layout → Letter-Doc").
- This explains how test accuracy (96%) exceeds what ~10% random label noise would allow: much of the noise is **systematic**, so it is learnable.
- Test accuracy therefore measures agreement with RVL-CDIP's conventions, not with a human's reading.

---

## 4. Hard pages: misclassified by all five trained models (22)

`figures/hard_pages_all_models_wrong.png`. **Category = my visual reading of the thumbnails, to be confirmed by the author.**

| idx | Label | E6 prediction (conf) | What the page is | Category |
|---|---|---|---|---|
| 268 | AD | News (0.59) | near-blank page, only "APPENDIX B" | label / junk |
| 751 | AD | Hand-Written (0.88) | mostly blank page with a handwritten note | label error |
| 1259 | AD | Letter (0.86) | order form (American Redemption Systems) | label error (form) |
| 1825 | AD | Letter (0.90) | memo on ad recall scores, with a table | label error (memo) |
| 3099 | Hand-Written | Letter (0.67) | typed letter with a large handwritten comment | ambiguous |
| 3456 | Hand-Written | Letter (0.90) | typed letter | label error |
| 4353 | Invoice | Hand-Written (0.57) | very faint, unreadable page with a stamp | unreadable |
| 4533 | Invoice | AD (0.94) | fax cover sheet in large letters ("1 COVER, 1 MEMO") | label error |
| 4617 | Invoice | Letter (0.85) | letter "Invoice for Services" | ambiguous |
| 4784 | Invoice | News (0.92) | acknowledgement receipt for a confidential report | ambiguous |
| 4869 | Invoice | News (0.91) | receipt form with an amount | model error |
| 6462 | Letter | Hand-Written (0.90) | handwritten memo on lined paper | label error |
| 6730 | Letter | Hand-Written (0.90) | handwritten notes on a memo pad | label error |
| 6788 | Letter | Hand-Written (0.92) | rotated handwritten note | label error |
| 7224 | Letter | Invoice (0.92) | financial status table | label error (budget/report) |
| 7278 | Letter | Hand-Written (0.88) | handwritten letter | ambiguous |
| 7345 | Letter | Hand-Written (0.87) | handwritten letter | ambiguous |
| 7740 | Letter | Hand-Written (0.89) | handwritten letter | ambiguous |
| 8778 | News | AD (0.56) | "photographic variance report" checklist form | label error (form) |
| 9326 | News | Invoice (0.68) | almost entirely dark, unreadable "EXHIBIT" page | unreadable |
| 10612 | Resume | AD (0.87) | near-blank letterhead page with black blobs | label error / unreadable |
| 11370 | Resume | Invoice (0.57) | text page with handwritten names (CV-like) | model error |

Preliminary count: **12 label errors, 6 ambiguous (4 of them handwritten letters), 2 unreadable, 2 real model errors.**
- Only ~2 of 22 shared errors are clearly the model's fault.
- **Handwritten letters** are the main ambiguous convention (Letter-Doc vs Hand-Written): 4 of the 22, plus 8 Letter → Hand-Written errors in E6's matrix.
- Several "label errors" are forms, memos or reports: RVL-CDIP has separate classes for them, but our 6-class subset forces them into the nearest label.

---

## 5. Implications for the next tasks

| Task | Implication |
|---|---|
| 2 (finish) | Add CLIP zero-shot (E7) and CLIP linear probe (E8); keep E6 as main unless E8 wins on val. Optional: second seed for E2/E6 to firm up the E2–E6 comparison. |
| 3 OCR + text | Text should help most where layout is ambiguous: Letter vs Hand-Written (typed vs handwritten words), AD vs News, Invoice vs Letter. Expect text to be weak on AD and Hand-Written. |
| 4 Fusion | Image models use layout only (224 ≈ 384), so OCR text is a complementary signal. Fuse E6 (or E2) val/test probabilities with the text model; tune the weight on val. |
| 5 Error analysis | Start from the 22 shared hard pages and the 46 E6 errors; separate label errors / ambiguous conventions / unreadable / model errors; test width and border shortcuts; Grad-CAM on a few pages. |
| Report | Present E5 as contamination evidence, E6 as main, E2 as the fully clean ImageNet result; report CIs and McNemar p-values; state that accuracy measures agreement with RVL-CDIP conventions. |

---

## 6. Caveats

- Single seed per model: rankings between models within ~1 point may change with another seed (e.g. E3 had the best val macro-F1 among E1–E4 but the lowest test accuracy).
- The content-free baseline was measured on the test split before the 3 junk pages were dropped (1,195 pages).
- The hard-page categories in Section 4 are a visual reading of thumbnails; confirm at full size before quoting counts.

---

## 7. Files

| What | File (`MyDrive/case1/`) |
|---|---|
| Comparison table | `tables/image_results.csv` |
| Runs (GPU, minutes, best epoch) | `tables/image_runs.csv` |
| Predictions (val/test) | `preds/E1..E6_val.csv`, `preds/E1..E6_test.csv`; E5 16-class: `preds/E5_*_rvl16.csv` |
| Weights | `models/E1.pt` … `models/E6.pt` |
| Histories, metrics | `runs/E*_history.csv`, `runs/E*_metrics.json` |
| Hard pages figure | `figures/hard_pages_all_models_wrong.png` |
| Confusion matrices, curves | `figures/` (one per experiment) |
