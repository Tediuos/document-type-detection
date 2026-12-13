# Document type detection on scanned pages

Classifying scanned document pages into six types (AD, Hand-Written, Invoice-Doc, Letter-Doc, News-Article, Resume-Doc) with image models, OCR + text models, and their fusion.

Author: Mohamed Yassine AOUIDET. AXA internship, Case Study 1: Document Type Detection.

- **Full report:** [`Case_Study1_AXA_AOUIDET_MohamedYassine.pdf`](Case_Study1_AXA_AOUIDET_MohamedYassine.pdf)
- **One summary per task:** [`results/`](results/)

## Results

All numbers are on the same 1,192 test pages, except the baseline (\*).

| Stage | Model | Test accuracy [95% CI] | Errors |
|---|---|---|---|
| Content-free baseline | 9 page statistics, gradient boosting | 65.2%\* | – |
| Text (OCR) | TF-IDF character n-grams (T2) / RoBERTa-base (T4) | 89.5% [87.8, 91.3] | 125 |
| Image, ImageNet pretraining | ConvNeXt-Tiny 384 px (E2) | 95.2% [94.0, 96.4] | 57 |
| Image, main model | DiT-base fine-tuned (E6) | 96.1% [95.0, 97.2] | 46 |
| Fusion, clean | E2 + RoBERTa (F5) | 96.2% [95.1, 97.3] | 45 |
| **Fusion, selected** | **Stacking of E6, T2, T4 + OCR statistics (F4)** | **96.7% [95.6, 97.7]** | **39** |
| Fusion, simulated human review | F4 on its 92% most confident pages (threshold chosen on validation) | 98.5% [97.6, 99.1] | 16 |

\* Measured on 1,195 test pages, before the last three placeholder pages were removed.

Macro precision, recall and F1, confusion matrices, per-class scores and McNemar tests for every model are in the report and in `results/`.

## What the data audit found

The dataset card does not mention any of these:

1. **Every page is stored through matplotlib's viridis colormap.** `src/preprocess.py` inverts it (mean error 5.4 grey levels, against 38.5 for a plain grayscale conversion).
2. **The pages are a random subset of the RVL-CDIP training split** (158 exact perceptual-hash matches with a public RVL-CDIP sample, none in its test part, p ≈ 10⁻⁸). None of our trained models uses RVL-CDIP labels; a DiT already fine-tuned on RVL-CDIP is run only as a contamination check, never selected.
3. **55 junk pages** (placeholders, archive sheets) are removed from all splits.
4. **Duplicate pages** (identical pixels or perceptual-hash distance 0) form 42 groups (126 pages); after junk removal, 37 groups (76 pages) remain, each kept inside one split.
5. **7 of 72 audited test labels are wrong** (9.7%, 95% CI 4.8–18.7%), close to the 8.1% estimated for RVL-CDIP by Larson et al. (EACL 2023).
6. **Page statistics alone reach 65.2%**, so each class seems to have been scanned in its own batch. The error analysis finds no use of these shortcuts by the models.

Split: 80 / 10 / 10, stratified by class and grouped by duplicates, seed 42 → 9,561 / 1,192 / 1,192 pages. (`split.json` lists 1,195 test pages: notebooks 02–05 drop the three short placeholder pages found after the split was saved.)

## Pipeline

| Notebook | Task | Runtime |
|---|---|---|
| `01_eda.ipynb` | Data audit, colormap inversion, junk and duplicates, split, label audit, content-free baseline, OCR preprocessing test | CPU |
| `02_image_model.ipynb` | Image models E1–E6: ConvNeXt-Tiny (224 and 384 px), ResNet-50, ViT-Small, DiT-base; DiT-RVL as a contamination check | GPU (A100) |
| `03_ocr_text.ipynb` | Tesseract 5.3.4 OCR on all 11,945 kept pages (inversion + 2× upscale, ~69 min on 8 CPU cores); text models T1–T3 (TF-IDF + logistic regression) and T4 (RoBERTa-base) | CPU, then GPU (T4) for RoBERTa |
| `04_fusion.ipynb` | Fusion of image and text probabilities: weighted averages, confidence-aware weights, stacking, clean pipeline | CPU |
| `05_error_analysis.ipynb` | Error categories, shortcut tests, robustness to modified pages, label noise, calibration and simulated human review | GPU for Part B |

`src/preprocess.py` holds the viridis inversion used by every notebook.

## How to run

The notebooks run on Google Colab (they were written in VS Code and run on a Colab kernel).

1. Run the notebooks in order, 01 to 05. Each one reads what the previous ones saved.
2. In each notebook:
   - choose the runtime from the table above;
   - mount Google Drive (first cells);
   - upload the `src/` folder to `/content`.
3. The data is downloaded from Hugging Face: [`prithivMLmods/Document-Type-Detection`](https://huggingface.co/datasets/prithivMLmods/Document-Type-Detection).
4. All outputs go to `/content/drive/MyDrive/case1/` (a copy is shared below, in "Model weights, figures and outputs"):

| Folder | Content |
|---|---|
| `splits/` | `split.json`, the train / val / test split used by every notebook |
| `figures/`, `tables/` | every figure and table |
| `ocr/` | OCR text and statistics of every kept page (`ocr_text.parquet`) |
| `models/` | trained models |
| `runs/` | training histories and metrics |
| `preds/` | validation and test predictions of every model |

Package versions used: see `requirements.txt`. Tesseract itself is a system package (`apt install tesseract-ocr`, version 5.3.4).

## Model weights, figures and outputs

The trained models are too large for GitHub. All outputs of the notebooks (model weights, figures, tables, predictions, OCR text and the split) are in a shared Google Drive folder, read-only for anyone with the link:

**[Google Drive: case1 outputs](https://drive.google.com/drive/folders/1LbpEZm22nkh1q-dSY4nJ-RIEa9IQ7mSS?usp=sharing)**

Main model files in that folder:

| File | Model |
|---|---|
| `models/E6.pt` + `runs/E6_metrics.json` | DiT-base, main image model (weights + normalisation) |
| `models/E2.pt` | ConvNeXt-Tiny 384 px, ImageNet-only image model |
| `models/T2.joblib` | TF-IDF character n-grams + logistic regression |
| `models/T4/` | fine-tuned RoBERTa-base (model + tokenizer) |
| `models/F4_stacker.joblib`, `models/fusion_params.json` | selected fusion |

## Repository structure

```
notebooks/   01_eda … 05_error_analysis (with outputs)
src/         preprocess.py (viridis inversion)
results/     EDA_FINDINGS, IMAGE_RESULTS, TEXT_RESULTS, FUSION_RESULTS, ERROR_RESULTS
report/      final report (PDF) and its LaTeX source
```

## Limits

- One training seed per model: differences of about one point are within noise.
- Test accuracy measures agreement with RVL-CDIP's labels, about one in ten of which is doubtful.
- DiT's unlabelled pretraining archive contains RVL-CDIP pages, so it has probably seen our images (never their labels). E2 and F5 are the results without any document pretraining.
