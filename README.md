# Breast Cancer Prediction Project 🎗️

An end-to-end Machine Learning pipeline to predict whether a breast tumor is **Malignant** or **Benign** based on cell nuclei measurements. This project serves as a practical demonstration of exploratory data analysis (EDA), data preprocessing, feature scaling, model training with Logistic Regression, and model evaluation.

---

## 🔍 Project Objective
The primary objective of this project is to build a classification model that can accurately distinguish between malignant (M) and benign (B) tumors using feature measurements computed from digitized images of fine needle aspirates (FNA) of breast masses.

---

## 📊 Dataset Overview
The model uses the `Cancer_Data.csv` dataset, which contains **569 samples** and **30 features** computed for each cell nucleus:
* **Target variable**: `diagnosis` (M = Malignant, B = Benign)
* **Key Features**:
  * **Mean values**: `radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, `concave points_mean`, `symmetry_mean`, `fractal_dimension_mean`
  * **Standard errors**: Standard errors for all mean values (e.g., `radius_se`)
  * **Worst values**: Largest or "worst" values for all mean values (e.g., `radius_worst`)

---

## 🛠️ Pipeline Steps

### 1. Load the Dataset
* Loaded the raw data from `Cancer_Data.csv` into a pandas DataFrame.

### 2. Exploratory Data Analysis (EDA)
* Inspected dataset dimensions and structure.
* Evaluated feature data types and null counts.
* Analyzed class distribution showing **357 benign (B)** and **212 malignant (M)** instances.

![Diagnosis Distribution](images/diagnosis_distribution.png)

### 3. Data Cleaning
* Dropped the unique identifier `id` and the empty `Unnamed: 32` column to prevent overfitting and noise.

### 4. Data Visualization
* Generated boxplots to visualize distribution differences of key features (like radius, perimeter, and area) across diagnoses.
* Plotted a correlation heatmap of mean features to analyze collinearity.

#### Feature Distributions (Box Plots)
![Radius & Texture Boxplots](images/boxplots_radius_texture.png)
![Perimeter & Area Boxplots](images/boxplots_perimeter_area.png)

#### Correlation Heatmap of Mean Features
![Correlation Heatmap](images/correlation_heatmap.png)

### 5. Preprocessing & Feature Scaling
* Mapped categorical labels to binary integer targets (`B` -> `0`, `M` -> `1`).
* Split the dataset into **80% Training** and **20% Testing** partitions.
* Scaled all feature columns to zero mean and unit variance using `StandardScaler`.

### 6. Model Training
* Trained a **Logistic Regression** classifier on the standardized training data.

### 7. Model Evaluation
* Evaluated test predictions using accuracy, precision, recall, F1-score, and a confusion matrix.

---

## 📈 Results & Evaluation

The trained Logistic Regression model achieved excellent performance on the test set:
* **Accuracy Score**: **97.37%**
* **Malignant Precision**: **100.00%** (0 false positives)
* **Malignant Recall**: **93.00%** (3 false negatives)

### Confusion Matrix:
```
               Predicted Benign (0)   Predicted Malignant (1)
Actual Benign          71                      0
Actual Malignant        3                     40
```

#### Confusion Matrix Heatmap
![Confusion Matrix Heatmap](images/confusion_matrix.png)

---

## 🚀 How to Run Locally

This project environment is managed via `uv`, an extremely fast Python package installer and runner.

### Prerequisites
Make sure you have `uv` installed. If not, install it using:
* **Windows (PowerShell)**:
  ```powershell
  irm https://astral.sh/uv/install.ps1 | iex
  ```
* **macOS / Linux**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### Run the Notebook
Launch Jupyter Lab or Notebook with the required dependencies:
```bash
uv run --with jupyter --with pandas --with numpy --with scikit-learn --with matplotlib --with seaborn jupyter lab
```
Open `Breast_Cancer_Prediction_test.ipynb` and run the cells!
