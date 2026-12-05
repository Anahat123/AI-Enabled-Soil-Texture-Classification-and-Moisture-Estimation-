# AI-Enabled Soil Texture Classification and Moisture Estimation using Remote Sensing and Computer Vision Techniques

Capstone, BE Computer Engineering, Thapar Institute of Engineering and Technology (CPG No. 2026-22)

Machine learning and deep learning pipelines that use NASA EMIT hyperspectral imagery to classify **soil texture** and estimate **surface soil moisture**. Every model is tested on places and dates it has not seen.

## Overview

Soil texture and surface soil moisture govern water retention, drainage and irrigation needs. Measuring them in the field or lab is slow and costly over large areas. NASA's EMIT imaging spectrometer records surface reflectance at 60 m in 285 bands (381–2493 nm), but has rarely been used for these tasks.

| | Soil texture | Soil moisture |
|---|---|---|
| Study area | Eastern San Joaquin Valley, California | Punjab and Haryana, India |
| Imagery | EMIT L2A, 4 dates in 2023 | EMIT L2A, 25 scenes from 14 dates (2023–2024) |
| Labels | USDA SSURGO (6 USDA texture classes) | NASA SMAP SPL3SMP_E, 9 km |
| Dataset | 84,252 pixels in 2,387 independent soil units | 34,025 samples, 1,084 date–cell labels |
| Task | Classification | Regression |

## Pipeline

1. **Pre-processing:** remove noisy and water-vapour bands (207 kept for texture, 225 for moisture); mask clouds, shadows, water, haze, snow, vegetation (NDVI > 0.25) and crop residue (2,100 nm band depth).
2. **Labelling:** a texture pixel is kept only if its SSURGO class is the same within 90 m. A moisture pixel takes the value of its SMAP cell (±1 day, quality-filtered).
3. **Features:** remove the date's median spectrum (texture), then add the Savitzky–Golay first derivative, soil features, spectral indices and PCA, fitted on training data only.
4. **Models:**
   - Texture: Random Forest, XGBoost, two 1D CNNs and a CNN + XGBoost ensemble, with predictions fused across dates.
   - Moisture: Ridge, SVR, Random Forest, Gradient Boosting, and 1D, 2D and dual-branch CNNs.
5. **Evaluation:**
   - Texture: spatial 5-fold CV over 9 km blocks (class-balanced fold assignment), plus leave-one-date-out.
   - Moisture: a four-way holdout separating unseen places from unseen dates.
   - Both are compared against simple baselines.

## Results

**Soil texture** (spatial 5-fold CV)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority baseline | 0.343 | 0.086 |
| Random Forest | 0.629 | 0.542 |
| XGBoost | 0.681 | 0.592 |
| **1D CNN** | **0.701** | **0.621** |
| 1D CNN-tuned | 0.674 | 0.601 |
| CNN + XGBoost | 0.694 | 0.614 |

The ensemble was most accurate on unseen dates (0.642), and fusing predictions across dates added 1.3–1.8 points of accuracy.

**Soil moisture** (cell-level R²)

| Model | Unseen place | Unseen place + date |
|---|---|---|
| Date-mean baseline | 0.882 | – |
| Ridge | 0.881 | 0.682 |
| SVR | 0.920 | 0.378 |
| Random Forest | 0.911 | 0.681 |
| **Gradient Boosting** | **0.920** | **0.696** |
| 1D CNN | 0.794 | 0.565 |
| 2D CNN | 0.901 | 0.200 |
| Dual-branch CNN | 0.884 | 0.165 |

On unseen dates alone, Ridge was best (0.772), while SVR dropped to 0.524.

## Repository contents

| Path | Description |
|---|---|
| `texture/01_study_area_and_dates.ipynb` | Study area, EMIT passes, download list |
| `texture/02_bare_soil_extraction.ipynb` | Cloud, land-use, NDVI and residue filters per granule |
| `texture/03_multidate_soil_sets.ipynb` | Bare-soil sets for the four dates |
| `texture/04_texture_classification.ipynb` | Labelling, models and evaluation |
| `texture/code/` | Shared helpers and `config.json` |
| `texture/01_discovery/`, `texture/05_multidate/` | Download list and processed bare-soil sets |
| `moisture/soil_moisture_estimation.ipynb` | Full moisture pipeline (downloads its own data) |

## Running the notebooks

- Run on Kaggle with one NVIDIA Tesla T4 GPU (16 GB); the random seed is fixed at 42.
- Texture: run 01 → 04 in order, or go straight to 04 using the processed sets in `05_multidate/`.
- Store NASA Earthdata credentials as Kaggle Secrets (a free account is the only one needed). The moisture pipeline takes about 3.6 hours.

## Tools and data sources

- **Tools:** Python 3.13, TensorFlow 2.21 (Keras), scikit-learn 1.6.1, XGBoost 3.4.1, NumPy, pandas, earthaccess, h5py, netCDF4, pystac-client, planetary-computer, rasterio
- **Data:** NASA EMIT L2A V002/V003 (LP DAAC), NASA SMAP SPL3SMP_E V006 (NSIDC), USDA SSURGO/gNATSGO and Cropland Data Layer. Processed files are shared with credit to NASA and USDA.

## Papers

- Soil texture: submitted to SmartCom 2027
- Soil moisture: submitted to ICHCSC 2027

## Team

Anahat Billing, Manasvi Agarwal, Shreya, Jasmandeep Singh Dhiman, Pranay Bansal

**Mentors:** Dr. Rinkle Rani (Professor) and Dr. Nidhi Kalra (Associate Professor)
