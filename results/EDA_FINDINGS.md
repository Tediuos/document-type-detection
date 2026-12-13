# EDA findings – Case Study 1: Document Type Detection

All numbers come from `notebooks/01_eda.ipynb` (run 4, 2026-12-09) and its tables in `MyDrive/case1/tables/`, unless marked otherwise.
Dataset: `prithivMLmods/Document-Type-Detection` (Hugging Face).

---

## 0. Key messages (for the presentation)

1. The images are stored through matplotlib's **viridis colormap**. We invert it and recover the original scans (error 5.4 grey levels vs 38.5 for a plain conversion).
2. The dataset is an **undocumented random subset of the RVL-CDIP training split** (158 exact matches, 100% same label, 0 in RVL's test portion, p ≈ 10⁻⁸). → No RVL-CDIP fine-tuned models.
3. **55 junk pages** (0.46%) carry no class information: placeholders and archive separator sheets, mostly labelled AD.
4. **About 10% of labels are wrong** in a manual audit of 72 test pages (7/72, 95% CI 4.8–18.7%).
5. **Page statistics alone reach 65.2% accuracy** (chance 16.7%). Width alone: 34.0%. → Real models must clearly beat 65%, and we must watch for shortcuts.
6. For OCR, **any grayscale conversion** is what matters (median words 15 → ~100). The 2× upscale adds ~20% words at 2× the time. Otsu adds nothing.

---

## 1. Basic structure

| Item | Value |
|---|---|
| Images | 12,000 JPEG, one HF split (`train`) |
| Classes | 6 × 2,000: AD, Hand-Written, Invoice-Doc, Letter-Doc, News-Article, Resume-Doc |
| Imbalance ratio | 1.00 |
| Height | 1,000 px for every image |
| Width | median 762 px (min 611, max 1,473) |
| Orientation | 99.7% portrait; 16 landscape (15 AD) |
| Unreadable files | 0 |

- **Dataset card mismatch:** the card describes nine document types, "scanned or photographed" images of variable resolution, and gives no source. None of this matches the files.
- Very wide pages (> 1,000 px): 18 AD, 1 Invoice. Very narrow pages (< 650 px): 32 AD, 15 News-Article.

---

## 2. Viridis colormap

**Evidence**
- 100% of images are RGB: yellow paper, purple ink.
- Paper pixel (253, 230, 36) vs viridis top entry (253, 231, 37).
- Median RGB distance of a page's pixels to the viridis palette: 1.3 (first page checked).
- 20.6% of pixels lie > 20 units from the palette (JPEG artefacts at ink edges); mapped to the nearest entry anyway.

**Fix:** `src/preprocess.py → viridis_to_gray()`. Inverts viridis with a 32×32×32 lookup table (array indexing only).

**Validation against the original scans** (158 pages with an exact RVL-CDIP match, table `inversion_validation.csv`):

| Method | Mean MAE (0–255) | Median MAE | Median Pearson r |
|---|---|---|---|
| `viridis_to_gray` | **5.38** | 4.44 | 0.973 |
| plain `convert("L")` | 38.49 | 38.75 | **0.992** |

- The inversion restores the true grey levels. Plain luminance keeps the order of levels slightly better, but turns white paper mid-grey (~215), which breaks every fixed threshold.
- 99.3% of matched pages have exactly the same size as their RVL original → the dataset creator only re-coloured, never resized.

**Consequence before the fix:** the "near-blank" metric was 0% (yellow is never white).

---

## 3. Provenance: a subset of the RVL-CDIP training split

**Method:** 64-bit phash of each recovered page vs the 6 matching classes of the public sample `hf-tuner/rvl-cdip-document-classification` (3,372 pages: 3,000 from RVL train, 372 from RVL test). Nearest RVL page per page.

**Distance distribution** (junk excluded, n = 11,948): 0: 158 · 2: 124 · 4: 109 · 6: 167 · 8: 347 · 10: 943 · 12: 2,235 · 14: 3,462 · 16: 3,112 · 18: 1,183 · 20: 108.
Two groups: matches (≤ 4) and a background centred near 14.

**Matches** (`rvl_overlap_by_class.csv`):

| Class | d = 0 | d ≤ 2 | Same label (d ≤ 2) |
|---|---|---|---|
| AD | 35 | 46 | 100% |
| Hand-Written | 17 | 42 | 97.6% |
| Invoice-Doc | 31 | 65 | 98.5% |
| Letter-Doc | 30 | 47 | 100% |
| News-Article | 23 | 37 | 100% |
| Resume-Doc | 22 | 45 | 100% |
| **All** | **158** | **282** | **99.3%** |

- **0 matches in the RVL test portion**, although it holds 11.0% of the sample. Expected at random: 17.4 of 158. Probability of 0: 9.5 × 10⁻⁹.
- Expected matches if our pages are a random sample of RVL train (20,000 pages/class; public sample 500/class; ours 2,000/class): **50 per class**. Observed at d ≤ 2: 37–47 (Invoice 65, inflated by shared printed forms).
- Our 282 matched pages fall in our splits as: train 235, val 26, test 21.
- Visual check: the 6 example pairs (`rvl_overlap_examples.png`) are the same documents.

**Consequences**
- Models fine-tuned on RVL-CDIP (e.g. `microsoft/dit-base-finetuned-rvlcdip`) have seen our test pages → **excluded**.
- ImageNet-pretrained backbones are safe.
- Self-supervised document models (e.g. `microsoft/dit-base`, pretrained on IIT-CDIP without labels) may have seen the images but not the labels → allowed only if disclosed.
- Known RVL-CDIP issues apply: label noise and near-duplicates (Larson et al., 2023).

---

## 4. Junk pages (no class information)

| Type | Pages | Labels | How found |
|---|---|---|---|
| "IMAGE NOT AVAILABLE ONLINE" placeholder (long text) | 35 | 34 AD, 1 Invoice | grayscale phash ≤ 12 from idx 958 |
| Same placeholder, other version | 5 | 3 AD, 2 News | conflicting exact-duplicate group (1063, 1334, 1845, 8370, 9184) |
| "ARCHIVE LOCATION SHEET" separator | 12 | 10 AD, 2 News | grayscale phash ≤ 12 (found at ≤ 6) from idx 1111 |
| **"IMAGE NOT AVAILABLE" short version** | **3** | **3 AD** | **manual audit: 971, 1060, 1085 (test split), not yet excluded in the notebook** |
| **Total** | **55 (0.46%)** | **50 AD, 4 News, 1 Invoice** | |

- **Action for notebooks 02+:** also drop idx 971, 1060, 1085 until the EDA notebook excludes them.
- Junk is concentrated in AD → AD has the noisiest labels.

---

## 5. Duplicates

- 13 groups of pixel-identical pages (61 images); 2 of them have conflicting labels (the placeholders).
- phash pairs scanned up to distance 4: 1,403 (d0: 660, d2: 195, d4: 548; odd distances never occur).
- Visual check: pairs at d = 2 and d = 4 are mostly **different pages sharing a printed form** (insertion orders, invoices, archive sheets) or a **black microfilm border**.
- With threshold 4, one group chained **98 unrelated pages** (75 invoices, 23 letters) and distorted the split (AD at 13.4% of val/test).
- **Decision:** group only at distance 0 → 42 groups, 126 images, largest 35 (placeholders). Each group stays inside one split.

---

## 6. Final split (run 4)

Stratified 80/10/10, seed 42, duplicate groups kept together, 52 junk pages excluded. Saved in `splits/split.json`.

| Split | Images | % |
|---|---|---|
| train | 9,561 | 80.02 |
| val | 1,192 | 9.98 |
| test | 1,195 | 10.00 |

- Every class is at 16.3–16.8% in every split. Max deviation: 0.02 points.
- After dropping 971/1060/1085 (all in test): **test = 1,192, AD test = 195**.

---

## 7. Label noise (manual audit)

- 72 random test pages (12 per class, seed 0), checked at full size by the author.
- **7 wrong labels / 72 = 9.7% (95% CI 4.8–18.7%)**:

| idx | Label | Problem |
|---|---|---|
| 971 | AD | placeholder page (junk) |
| 1826 | AD | press-style text page, not an advert |
| 3626 | Hand-Written | short typed note |
| 6719 | Letter-Doc | interoffice memo (RVL has a separate memo class) |
| 6815 | Letter-Doc | interoffice memo |
| 7740 | Letter-Doc | handwritten letter (also fits Hand-Written) |
| 7992 | Letter-Doc | handwritten title page ("Competitive Analysis 1979") |

- Also: idx 1217 (AD) is a handwritten ad-tracking note; RVL-CDIP labels it "advertisement" too → the noise comes from RVL-CDIP itself.
- **Consequence:** test accuracy has a ceiling well below 100%. Errors on such pages are label errors, not model errors → separate them in the error analysis.

---

## 8. Image quality

| Indicator | All | Notes |
|---|---|---|
| Near-blank pages (≥ 99% white) | 20 (0.17%) | kept |
| Low contrast (std ≤ 20) | 153 (1.27%) | Invoice 1.95%, AD/Letter 1.5% |
| Blurry (Laplacian var ≤ 100) | 1 (0.01%) | negligible |
| Black border (≥ 50% dark in outer 5%) | 83 (0.69%) | AD 2.0%, Hand-Written 1.45%, News/Resume 0% |

Per-class medians (`scan_statistics_medians_by_class.csv`):

| Class | Width | Brightness | Contrast | Ink fraction | Border dark | Ink in left half |
|---|---|---|---|---|---|---|
| AD | 762 | 203 | 78.9 | **0.140** | **0.063** | 0.49 |
| Hand-Written | 754 | 239 | 38.0 | 0.017 | **0.049** | 0.45 |
| Invoice-Doc | 764 | 241 | 33.6 | 0.012 | 0.006 | 0.54 |
| Letter-Doc | 770 | 241 | 34.7 | 0.011 | 0.020 | 0.54 |
| News-Article | 775 | 231 | 43.5 | 0.020 | 0.001 | 0.52 |
| Resume-Doc | 754 | 237 | 33.4 | 0.002 | 0.000 | **0.70** |

---

## 9. Scan signatures and shortcuts

- **Width:** 90% of Resume pages are exactly 754 px wide (Hand-Written 59%, others 28–37%). Each class seems to come from its own scanning batch.
- **Mean image per class** (`class_mean_images.png`):
  - Resume: hole-punch dots in the left margin; ink concentrated on the left (70%).
  - Invoice: dark band at the bottom of the page (microfilm number bar on part of the pages).
  - Hand-Written and Letter: dark side and bottom edges (scan frame).
  - AD and News-Article: dark central mass (pictures, dense columns).
- **Similar classes** (correlation of class mean images): AD/News 0.963, News/Resume 0.862, AD/Resume 0.814. Hand-Written is the most distinct (≤ 0.45).

---

## 10. Content-free baseline (no reading of the content)

HistGradientBoosting on 9 statistics per recovered page (192×256, dark = grey < 100), trained on train, tested on test (`content_free_baseline.csv`):

| Features | Test accuracy | Macro-F1 |
|---|---|---|
| none (majority class) | 16.7% | 0.048 |
| width only | 34.0% | 0.299 |
| width + aspect | 34.0% | 0.299 |
| **all 9 statistics** | **65.2%** | **0.652** |

Permutation importance (drop in macro-F1): ink fraction 0.244 · brightness 0.160 · width 0.155 · dark border 0.144 · contrast 0.079 · dark bottom band 0.049 · ink left half 0.044 · ink top half 0.029 · aspect 0.

- **Floor for real models: 65.2%.**
- Width and dark borders are scanning artefacts, not content → shortcut risks to test in the error analysis (Grad-CAM, accuracy on bordered vs clean pages).

---

## 11. Legibility at model input size

| Input height | Downscale factor | Effect |
|---|---|---|
| 224 px | 4.46× | body text unreadable, layout only |
| 384 px | 2.60× | large text readable |
| 512 px | 1.95× | most text readable |

→ Train the image model at **384 px or more**. Keep the aspect ratio if possible (padding), but remember that width is a shortcut.

---

## 12. OCR

**Tesseract 5.3.4, Colab CPU.**

**Ablation** (60 test pages, 10 per class, `ocr_ablation.csv`):

| Input | Median words | Pages with no word | Mean confidence | s/page |
|---|---|---|---|---|
| stored RGB | 15 | 23.3% | 45.1 | 1.11 |
| plain grayscale | 101 | 6.7% | **63.5** | 1.77 |
| viridis inversion | 106 | 8.3% | 57.6 | 1.67 |
| inversion + Otsu | 105 | 8.3% | 51.3 | 1.79 |
| inversion + 2× + Otsu | **128.5** | **1.7%** | 54.9 | 3.14 |

Median words per class:

| Class | RGB | Gray | Inversion | Inv + 2× + Otsu |
|---|---|---|---|---|
| AD | 3.5 | 21.5 | 7.5 | 43.5 |
| Hand-Written | 6.5 | 52.5 | 54.5 | 58.5 |
| Invoice-Doc | 18.5 | 97.0 | 76.5 | 109.5 |
| Letter-Doc | 35.0 | 140.5 | 129.5 | 146.5 |
| News-Article | 21.0 | 137.5 | 217.0 | 286.5 |
| Resume-Doc | 144.5 | 306.5 | 259.5 | 273.0 |

Mean confidence per class (plain gray): Resume 81.4 · Letter 78.8 · Invoice 59.3 · News 58.5 · AD 56.3 · Hand-Written 44.9.

**Conclusions**
- The big gain comes from **converting to grayscale at all**, not from the exact inversion.
- **Otsu adds nothing** (Tesseract binarises internally).
- **2× upscale:** +20% words, 0 pages left without text in AD, but 2× slower.
- Hand-Written OCR text is mostly noise (confidence 35–45) → the text model will be weak there.
- AD: few words, and part of them are read from pictures.
- **Time budget for all 11,945 pages:** ~1.8 s/page (gray) or ~3.1 s/page (inv + 2×). On one core: 6 h or 10 h. Must run in parallel on all CPU cores.

Earlier 120-page comparison (20/class, mixed splits, run 3): stored RGB vs inversion + 2× + Otsu → no text 30.0% → 0.8%, median words 16 → 137, confidence 53.7 → 54.9, 0.96 → 3.11 s/page.

---

## 13. Implications for the next notebooks

| Notebook | Decision |
|---|---|
| All | Load `splits/split.json`; also drop idx 971, 1060, 1085 |
| All | First preprocessing step: `viridis_to_gray` |
| 02 image model | ImageNet-pretrained CNN/ViT only (no RVL-CDIP fine-tuned weights); input ≥ 384 px; grayscale replicated to 3 channels |
| 02 image model | Baselines to beat: 65.2% (content-free); report macro-F1 + confusion matrix |
| 03 OCR + text | OCR on grayscale (plain or inversion), 2× upscale if time allows; parallel; cache text to CSV |
| 03 OCR + text | Expect weak results on Hand-Written and AD |
| 04 fusion | Image and text should be complementary: text strong on Resume/Letter/News, image strong on AD/Hand-Written |
| 05 error analysis | Separate label errors (≈10%) from model errors; test width/border shortcuts; check AD↔News and Letter↔memo-like confusions |

---

## 14. Figures and tables to reuse

| Purpose | File (`MyDrive/case1/`) |
|---|---|
| Colormap finding | `figures/viridis_before_after.png` |
| Provenance proof | `figures/rvl_overlap_examples.png`, `figures/rvl_nearest_distance_histogram.png`, `tables/rvl_overlap_by_class.csv` |
| Junk pages | `figures/junk_pages.png`, `tables/junk_pages_by_class.csv` |
| Duplicates / threshold choice | `figures/near_duplicate_pairs_by_distance.png` |
| Class signatures | `figures/class_mean_images.png`, `figures/class_mean_image_correlation.png` |
| Legibility | `figures/legibility_zoom_views.png` |
| OCR | `figures/ocr_comparison_by_class.png`, `tables/ocr_ablation.csv` |
| Content-free baseline | `figures/content_free_permutation_importance.png`, `tables/content_free_baseline.csv` |
| Label audit | `figures/label_audit_*.png` |
| Split | `tables/split_sizes.csv`, `tables/split_class_counts.csv` |

---

## 15. Open items

- EDA notebook: add template idx 971 to the junk filter; add the OCR ablation and the label audit as notebook sections (currently produced by temporary cells).
- The OCR ablation uses 60 pages: the gap between plain gray and inversion (confidence 63.5 vs 57.6) may move on a larger sample.

## References
- Harley, Ufkes, Derpanis. Evaluation of deep convolutional nets for document image classification and retrieval. ICDAR 2015 (RVL-CDIP).
- Larson, Lim, Leach. On evaluation of document classification with RVL-CDIP. EACL 2023.
- Scius-Bertrand et al. Zero-shot prompting and few-shot fine-tuning: revisiting document image classification using large language models. arXiv:2412.13859, 2024.
- Smith. An overview of the Tesseract OCR engine. ICDAR 2007.
- Otsu. A threshold selection method from gray-level histograms. IEEE Trans. SMC, 1979.
