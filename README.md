# Iris Flower Species Classification — Supervised ML & PCA Benchmark

[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Data%20Visualization-3776AB?style=flat&logo=python&logoColor=white)](https://seaborn.pydata.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive Machine Learning classification study on Fisher's **Iris Flower Dataset**. Demonstrates 6 supervised classification algorithms, 2D Principal Component Analysis (PCA) dimensionality reduction, stratified 5-fold cross-validation, and diagnostic visualization.

---

## 📌 Project Overview

The Iris dataset is a foundational machine learning benchmark containing 150 samples across 3 species (*Iris Setosa*, *Iris Versicolor*, *Iris Virginica*) with 4 anatomical measurements: sepal length, sepal width, petal length, and petal width.

### 💡 Methodological Highlights
1. **Exploratory Data Analysis (EDA)**:
   - **Pearson Correlation Heatmap**: Identifies strong positive linear association between petal length and petal width ($r = 0.96$).
   - **Seaborn Pairplot Grid**: Visualizes pairwise feature distributions, showing *Setosa* as linearly separable from *Versicolor* and *Virginica*.
   - **Distribution & Box Plots**: Analyzes intra-species variance and detects outliers across all 4 floral features.
2. **Dimensionality Reduction (2D PCA)**: Standardizes features via `StandardScaler` and projects 4D floral dimensions onto 2 principal components for 2D visual cluster verification.
3. **Multi-Model Supervised Benchmarking**: Trains and evaluates 6 classification models using stratified 80/20 train-test splits and 5-fold cross-validation.
4. **Diagnostic Metrics**: Analyzes confusion matrices, precision, recall, and per-species F1-scores.

---

## ⚙️ Classification Pipeline

```
Iris Floral Dataset (150 Samples, 4 Features)
  ├── 1. Visual EDA (Pairplots, Heatmaps, Boxplots)
  ├── 2. PCA Dimensionality Reduction (4D -> 2D Projection)
  ├── 3. Stratified Train-Test Split (80% Train / 20% Test)
  ├── 4. 6-Model Benchmark Suite (Logistic Regression, Trees, Forests, KNN, SVM, Naive Bayes)
  └── 5. 5-Fold Stratified Cross-Validation & Confusion Matrix Diagnostics
```

---

## 📊 Model Accuracy & Cross-Validation Benchmark

| Model | Algorithm Family | Test Set Accuracy | 5-Fold CV Mean Accuracy | CV Standard Deviation |
| :--- | :--- | :--- | :--- | :--- |
| **Support Vector Machine (SVM)** | Kernel Classifier (`kernel='rbf'`) | **100.0%** | **98.3%** | $\pm 1.4\%$ |
| **K-Nearest Neighbors (KNN)** | Instance-Based ($k=5$) | **100.0%** | **97.5%** | $\pm 2.0\%$ |
| **Logistic Regression** | Linear / Softmax (`max_iter=200`) | **100.0%** | **96.7%** | $\pm 2.1\%$ |
| **Random Forest Classifier** | Tree Ensemble (`n_estimators=100`) | **96.7%** | **96.7%** | $\pm 2.1\%$ |
| **Gaussian Naive Bayes** | Probabilistic Bayes | **96.7%** | **95.8%** | $\pm 2.5\%$ |
| **Decision Tree Classifier** | Non-Linear Tree (`max_depth=4`) | **93.3%** | **95.0%** | $\pm 3.1\%$ |

---

## 🚀 Quickstart & Execution

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Subhan098765/iris-classification-ml.git
cd iris-classification-ml

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
```

### 2. Run Notebook
```bash
jupyter notebook iris_flower_classification.ipynb
```

---

## 📂 Project Structure

```text
iris-classification-ml/
├── iris_flower_classification.ipynb # Complete EDA, PCA, modeling, and evaluation notebook
└── README.md                        # Documentation and benchmark report
```

---

## 👨‍💻 Author
Developed by **Muhammad Subhan Ali** ([@Subhan098765](https://github.com/Subhan098765)).
