AI-Enabled Soil Texture Classification and Moisture Estimation using Remote Sensing and Computer Vision Techniques

Capstone, BE Computer Engineering, Thapar Institute of Engineering and Technology (CPG No. 2026-22)

Machine learning and deep learning pipelines that use NASA EMIT hyperspectral imagery to classify soil texture and estimate surface soil moisture. Every model is tested on places and dates it has not seen.

Overview

Soil texture and surface soil moisture govern water retention, drainage and irrigation needs. Measuring them in the field or the lab is slow and costly over large areas. NASA's EMIT imaging spectrometer records surface reflectance at 60 m in 285 bands (381–2493 nm). It has rarely been used for these tasks.

	Soil texture	Soil moisture
Study area	Eastern San Joaquin Valley, California	Punjab and Haryana, India
Imagery	EMIT L2A, 4 dates in 2023	EMIT L2A, 25 scenes from 14 dates (2023–2024)
Labels	USDA SSURGO (6 USDA texture classes)	NASA SMAP SPL3SMP_E, 9 km
Dataset	84,252 pixels in 2,387 independent soil units	34,025 samples, 1,084 date–cell labels
Task	Classification	Regression
Pipeline
Data acquisition: EMIT L2A reflectance (V002) and mask (V003); SSURGO and the USDA Cropland Data Layer for texture; SMAP for moisture.
Pre-processing: remove noisy and water-vapour bands (207 bands kept for texture, 225 for moisture); mask clouds, shadows, water, haze, snow, vegetation (NDVI > 0.25) and crop residue.
Labelling: a texture pixel is kept only if its SSURGO class is the same within 90 m. A moisture pixel takes the value of its SMAP cell (±1 day, filtered by quality level).
Features: remove the date's median spectrum (texture), then add the Savitzky–Golay first derivative, soil features, spectral indices and PCA. Scalers and PCA are fitted on training data only.
Models:
Texture: Random Forest, XGBoost, two 1D CNNs and a CNN + XGBoost ensemble, with predictions fused across dates.
Moisture: Ridge, SVR, Random Forest, Gradient Boosting, and 1D, 2D and dual-branch CNNs.
Evaluation:
Texture: spatial 5-fold cross-validation over 9 km blocks, plus leave-one-date-out.
Moisture: a four-way holdout that separates unseen places from unseen dates.
Both tasks are compared against simple baselines.
Results

Soil texture (spatial 5-fold CV)

Model	Accuracy	Macro-F1
Majority baseline	0.343	0.086
Random Forest	0.629	0.542
XGBoost	0.681	0.592
1D CNN	0.701	0.621
1D CNN-tuned	0.674	0.601
CNN + XGBoost	0.694	0.614
The ensemble was the most accurate on unseen dates (0.642).
Fusing predictions across dates added 1.3–1.8 percentage points of accuracy.

Soil moisture

On unseen places, SVR and Gradient Boosting reached R² = 0.920. A date-mean baseline already scored 0.882.
With both place and date unseen, Gradient Boosting (R² = 0.696) and Ridge (0.682) held up, while the CNNs fell below 0.21.
Repository contents
File	Description
soil-texture-v5-final.ipynb	Soil texture classification pipeline
EMIT_SMAP_SoilMoisture_v4_kaggle_1.ipynb	Soil moisture estimation pipeline
Running the notebooks
Both notebooks run on Kaggle with a single NVIDIA Tesla T4 GPU (16 GB).
Store your NASA Earthdata credentials as Kaggle Secrets. A free NASA Earthdata account is the only account needed.
The random seed is fixed at 42.
The full moisture pipeline takes about 3.6 hours on one T4 GPU.
Tools
Language: Python 3.13
ML / DL: TensorFlow 2.21 (Keras), scikit-learn 1.6.1, XGBoost 3.4.1
Data: NumPy, pandas
Data access: earthaccess, netCDF4, h5py (moisture); pystac-client, planetary-computer, rasterio (texture)
Papers
Soil texture: submitted to SmartCom 2027
Soil moisture: submitted to ICHCSC 2027
Team
Anahat Billing
Manasvi Agarwal
Shreya
Jasmandeep Singh Dhiman
Pranay Bansal

Mentors: Dr. Rinkle Rani (Professor) and Dr. Nidhi Kalra (Associate Professor)

Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, Patiala
