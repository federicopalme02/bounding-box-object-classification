# Video Bounding-Box Object Classification

End-to-end supervised Machine Learning project in Python focused on classifying objects detected across video frames (`person`, `package`, `car`) using spatial bounding-box coordinates and temporal frame features.

The workflow covers from-scratch algorithm implementations, exploratory data analysis, outlier handling, and a comparative benchmark of five classifiers with hyperparameter optimization in Scikit-Learn.

---

## Dataset Overview

The dataset contains bounding-box annotations extracted from video frames:

* **Features:** `x_min`, `x_max`, `y_min`, `y_max` (bounding-box coordinates) and `frame` (video frame index).
* **Target (`type`):** 3 object classes:
  * `1` — `person` (1,211 cleaned samples)
  * `2` — `package` (755 cleaned samples)
  * `3` — `car` (290 cleaned samples)
* **Files in `data/`:**
  * `manuale.csv`: 30 balanced samples (`11 car`, `10 package`, `9 person`) used to validate from-scratch implementations.
  * `training.csv`: Raw dataset (2,263 records) containing malformed entries and outliers.
  * `training2.csv`: Cleaned dataset (2,256 records) ready for model training.

---

## Methodology & Workflow

### 1. From-Scratch Classifiers (`notebooks/01_manual_classifiers.ipynb`)
Implemented core supervised algorithms without high-level ML wrappers on `manuale.csv` (80/20 train-test split, `StandardScaler` normalization, and bias term):
* **Multinomial Logistic Regression:** Built with custom Softmax activation, Cross-Entropy loss, and Gradient Descent (`lr = 0.1`, `1,000` iterations), achieving **95.83%** training accuracy.
* **K-Nearest Neighbors (KNN):** Built using Euclidean distance and majority voting, achieving **93.33%** accuracy with `k = 1`.

### 2. Data Cleaning & Exploratory Data Analysis (`notebooks/02_eda_and_data_cleaning.ipynb`)
* Removed malformed columns (`Unnamed: 6`) and inconsistent/missing target labels (`?`, invalid codes, `NaN`), reducing the dataset from 2,263 to 2,256 valid records.
* Capped feature outliers using **1st and 99th percentile winsorization** to preserve sample size while limiting extreme value distortion.
* Analyzed feature distributions and inter-variable relationships via **boxplots, histograms, pairplots, and correlation matrices**.

### 3. Scikit-Learn Model Benchmark & Tuning (`notebooks/03_*` & `04_*`)
Trained and evaluated five classifiers on `training2.csv`:
* **Multinomial Logistic Regression**
* **K-Nearest Neighbors (KNN)**
* **Decision Tree**
* **Gaussian Naive Bayes**
* **Perceptron**

Each model was evaluated using **Cross-Validation**, **Learning Curves** (to diagnose bias/variance behavior across training set sizes), **Validation Curves**, and **`GridSearchCV`** for hyperparameter tuning.

---

## Repository Structure

```text
├── notebooks/      # Jupyter notebooks for manual models, EDA, and Scikit-Learn experiments
├── data/           # Raw, cleaned, and manual benchmark CSV datasets
├── docs/           # Full technical report (Italian) with mathematical formulations
└── README.md
