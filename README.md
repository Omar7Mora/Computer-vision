# Computer vision portfolio

Thirteen experiments for CSE381 / CSE5635. The first ten follow selected briefs from the course catalog. The three Tier 4 projects tackle problems outside all 18 briefs, covering dense 3D reconstruction, camera motion correction and pixel-level manufacturing inspection.

**Start with [the panorama](tier1/p02_panorama_stitcher/02_panorama_stitcher.ipynb)** for an example with real photographs, or [Arabic OCR](tier3/p09_arabic_ocr/09_arabic_ocr.ipynb) to see a complete training and evaluation experiment. Each notebook includes its own Python code, intermediate images, metrics, limitations and a follow-up experiment. The saved plots let you inspect a run before executing anything.

## Browse by tier

| Folder | Projects |
|---|---|
| [Tier 1 · Foundations](tier1/) | 01–04 · Document scanning, panoramas, coin counting and exam grading |
| [Tier 2 · Intermediate](tier2/) | 05–07 · Produce sizing, HDR fusion and augmented reality |
| [Tier 3 · Advanced](tier3/) | 08–10 · Leaf disease, Arabic OCR and chest radiographs |
| [Tier 4 · Original projects](tier4/) | 11–13 · Stereo depth, video stabilization and industrial defects |

Each project folder contains its standalone Colab notebook and `main.py`. The Python scripts share utilities in [visionlab](visionlab/). The [resources](resources/) folder contains the capture guide and printable targets.

## Run in Google Colab

1. Click **Open in Colab** in the [project index](#project-index) or at the top of any notebook. For private repository access, sign in to GitHub through Colab with an account that can read this repository.
2. Use a standard Python CPU runtime and choose **Runtime → Run all**. Allow several minutes for Arabic OCR. The data and pretrained weights download on demand. No API key, Drive mount or GPU is required.
3. Use **Files → Upload** to try a local sample where supported. Set the indicated path, for example `path = "/content/photo.jpg"`, then rerun the relevant cells. Download files under `outputs/` before closing the runtime.

If Colab cannot access GitHub, download the individual `.ipynb` from the project's folder and choose **File → Upload notebook** in [Colab](https://colab.research.google.com/).

The notebooks were executed with local Jupyter kernels on Python 3.12. The hosted Colab runtime can change its preinstalled packages. For a reproducible local environment use the versions in [requirements.txt](requirements.txt).

## Project index

The numbers in the first column belong to this portfolio. The catalog column refers to the original brief. Measurements below are from the included runs.

| Tier · project | Catalog | Notebook | Run | Python | Evaluation |
|---|---:|---|---|---|---|
| 1 · 01 | 1 | [Document scanner](tier1/p01_document_scanner/01_document_scanner.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier1/p01_document_scanner/01_document_scanner.ipynb) | [Source](tier1/p01_document_scanner/main.py) | All four corners recovered on one simulated photo |
| 1 · 02 | 3 | [Landmark panorama](tier1/p02_panorama_stitcher/02_panorama_stitcher.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier1/p02_panorama_stitcher/02_panorama_stitcher.ipynb) | [Source](tier1/p02_panorama_stitcher/main.py) | 3 waterfront photos, median inlier errors 0.18 and 0.17 px |
| 1 · 03 | 4 | [Egyptian coin counter](tier1/p03_egyptian_coin_counter/03_egyptian_coin_counter.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier1/p03_egyptian_coin_counter/03_egyptian_coin_counter.ipynb) | [Source](tier1/p03_egyptian_coin_counter/main.py) | 7 simulated coins, EGP 4.50 recovered |
| 1 · 04 | 5 | [Bubble sheet grader](tier1/p04_bubble_sheet_grader/04_bubble_sheet_grader.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier1/p04_bubble_sheet_grader/04_bubble_sheet_grader.ipynb) | [Source](tier1/p04_bubble_sheet_grader/main.py) | 120 simulated decisions, 12 correctly sent to review |
| 2 · 05 | 8 | [Calibrated produce sizing](tier2/p05_produce_sizing/05_produce_sizing.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier2/p05_produce_sizing/05_produce_sizing.ipynb) | [Source](tier2/p05_produce_sizing/main.py) | 0.11 mm mean axis error on two planar targets |
| 2 · 06 | 10 | [Multi-exposure HDR](tier2/p06_hdr_fusion/06_hdr_fusion.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier2/p06_hdr_fusion/06_hdr_fusion.ipynb) | [Source](tier2/p06_hdr_fusion/main.py) | Usable RGB coverage rose from 98.6% to 100% across 5 exposures |
| 2 · 07 | 12 | [AR exhibit guide](tier2/p07_ar_exhibit_guide/07_ar_exhibit_guide.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier2/p07_ar_exhibit_guide/07_ar_exhibit_guide.ipynb) | [Source](tier2/p07_ar_exhibit_guide/main.py) | Detected all 12 virtual poses, 0.61 mm median translation error |
| 3 · 08 | 13 | [Potato leaf disease](tier3/p08_potato_leaf_disease/08_potato_leaf_disease.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier3/p08_potato_leaf_disease/08_potato_leaf_disease.ipynb) | [Source](tier3/p08_potato_leaf_disease/main.py) | 26/30 correct with kNN, 27/30 with transfer learning |
| 3 · 09 | 14 | [Arabic character OCR](tier3/p09_arabic_ocr/09_arabic_ocr.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier3/p09_arabic_ocr/09_arabic_ocr.ipynb) | [Source](tier3/p09_arabic_ocr/main.py) | 90.6% accuracy on 3,360 held-out letters |
| 3 · 10 | 18 | [Chest radiograph benchmark](tier3/p10_chest_radiographs/10_chest_radiographs.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier3/p10_chest_radiographs/10_chest_radiographs.ipynb) | [Source](tier3/p10_chest_radiographs/main.py) | ROC AUC 0.914, 17 false negatives and 81 false positives on 624 images |
| 4 · 11 | — | [Stereo depth estimation](tier4/p11_stereo_depth/11_stereo_depth.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier4/p11_stereo_depth/11_stereo_depth.ipynb) | [Source](tier4/p11_stereo_depth/main.py) | 1.11 px mean disparity error at 83.0% coverage |
| 4 · 12 | — | [Video stabilization](tier4/p12_video_stabilization/12_video_stabilization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier4/p12_video_stabilization/12_video_stabilization.ipynb) | [Source](tier4/p12_video_stabilization/main.py) | RMS jitter fell from 18.53 to 1.14 px/frame² with simulated shake |
| 4 · 13 | — | [Industrial defect localization](tier4/p13_industrial_defects/13_industrial_defects.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Omar7Mora/Computer-vision/blob/main/tier4/p13_industrial_defects/13_industrial_defects.ipynb) | [Source](tier4/p13_industrial_defects/main.py) | Pixel IoU 0.316, 1 missed defective tile and 1 clean tile flagged in 14 |

### What the numbers mean

- Projects 01, 03, 04, 05, 07 and 12 use controlled geometry, rendered targets or injected motion. These runs check correctness under known conditions. Test physical captures separately before claiming real-world accuracy. The [print kit](resources/print-kit.pdf) and [capture guide](resources/experiments.md) support those tests.
- Project 08 improved by **one test image**. That small difference does not establish that transfer learning will win on field images. Project 09 recognizes individual letters and keeps disconnected dots. It does not read connected handwriting.
- Project 10 is an **educational benchmark only**. Sensitivity was 95.6% and specificity was 65.4%. Do not use the classifier for clinical decisions or upload private medical images.
- Project 13 often locates the region of a cavity but its boundary estimates remain rough. A hit requires at least one overlapping pixel. The stricter IoU score measures the actual mask overlap.

## Run from Python

From the repository root on Linux or macOS with Python 3.12, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m tier1.p01_document_scanner.main
python -m pytest -q
```

Use the same module pattern for every Python link in the table. For example, `python -m tier4.p12_video_stabilization.main` exports a side-by-side video under `outputs/comparison.mp4`. For scripts alone install `requirements.txt`. Images within the algorithms are RGB or single-channel grayscale. An image coordinate is written as (x, y), and array indices are [y, x].

The [data and evaluation notes](resources/experiments.md) explain the download sources, splits, calibration and limitations. The first run of projects 02, 06, 08–10 and 13 requires HTTPS access to raw.githubusercontent.com. Cached files under `.cv-data/` are checked against SHA-256 digests. No model training or network downloads are needed for the offline tests.

## Reproduce or extend the portfolio

Edit the Python source first. In each `demo()`, comments starting with `# %%` separate notebook steps. Run `python tools/notebooks.py --run 1` to regenerate one notebook with its outputs or omit the project number to run all thirteen in separate kernels. Without `--run`, regeneration writes notebooks without output. Use `python -m tools.print_kit` to rebuild the PDF.

The tests check geometry, error handling, measurements, model utilities, video I/O and consistency between source and notebook cells. The full notebook run separately exercises downloads, training and plots.
