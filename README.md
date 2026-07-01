# 🎗️ Breast Cancer Prediction — 5-Day ML Project

A beginner-friendly, step-by-step Machine Learning project to predict whether a breast tumor is **Malignant (M)** or **Benign (B)** using Logistic Regression. The entire pipeline is broken down into **5 structured days** — from loading raw data all the way to evaluating the final model.

---

## 🔍 Project Objective

Build a binary classification model that accurately predicts tumor diagnosis based on measurements of cell nuclei, computed from digitized images of fine needle aspirates (FNA) of breast masses.

- **Dataset**: `Cancer_Data.csv`
- **Target**: `diagnosis` — `M` (Malignant) or `B` (Benign)
- **Algorithm**: Logistic Regression
- **Final Accuracy**: ✅ **97.37%**

---

## 📁 Project Structure

```
breast-cancer-prediction/
│
├── Breast_Cancer_Prediction_test.ipynb   # Main Jupyter Notebook
├── Cancer_Data.csv                        # Raw Dataset
├── README.md                              # Project Documentation
└── images/
    ├── diagnosis_distribution.png
    ├── boxplots_radius_texture.png
    ├── boxplots_perimeter_area.png
    ├── correlation_heatmap.png
    └── confusion_matrix.png
```

---

## 📅 DAY 1 — Project Setup & Data Loading

### 🎯 Goal
Set up the environment, import all required libraries, and load the dataset for the first time.

### 📦 Libraries Used
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
```

### 📥 Load the Dataset
```python
df = pd.read_csv('Cancer_Data.csv')
df.head()
```

### 📊 Dataset Overview
| Property | Value |
|----------|-------|
| Total Samples | 569 |
| Total Columns | 33 |
| Usable Feature Columns | 30 |
| Target Column | `diagnosis` |
| Malignant (M) | 212 |
| Benign (B) | 357 |

---

## 📅 DAY 2 — Exploratory Data Analysis (EDA)

### 🎯 Goal
Understand the dataset structure, data types, and statistical properties of each feature.

### 🔍 Steps Performed
- Checked dataset shape: `(569, 33)`
- Inspected data types and null counts using `df.info()`
- Reviewed summary statistics using `df.describe()`
- Explored class distribution with `df['diagnosis'].value_counts()`

### 💡 Key Findings
- The `Unnamed: 32` column contains **569 null values** (completely empty — must be dropped)
- The `id` column is a unique identifier — not useful for prediction
- The dataset is **slightly imbalanced**: 63% Benign vs 37% Malignant, which is acceptable for Logistic Regression

![Diagnosis Distribution](images/diagnosis_distribution.png)

---

## 📅 DAY 3 — Data Cleaning & Visualization

### 🎯 Goal
Remove noise from the dataset and create meaningful visualizations to understand feature distributions and correlations.

### 🧹 Data Cleaning
```python
# Drop the 'Unnamed: 32' column (all NaN) and 'id' (not a feature)
df = df.drop(columns=['Unnamed: 32', 'id'], errors='ignore')
```

After cleaning:
- ✅ 0 missing values remaining
- ✅ 31 columns reduced to **31 → 30 feature columns + 1 target**

### 📊 Visualizations

#### Box Plots — Feature Distributions by Diagnosis
Malignant tumors consistently show higher values for size-related features like `radius_mean`, `perimeter_mean`, and `area_mean`.

![Radius & Texture Boxplots](images/boxplots_radius_texture.png)
![Perimeter & Area Boxplots](images/boxplots_perimeter_area.png)

#### Correlation Heatmap of Mean Features
`radius_mean`, `perimeter_mean`, and `area_mean` are highly correlated (≥ 0.99), indicating strong multicollinearity among size features.

![Correlation Heatmap](images/correlation_heatmap.png)

---

## 📅 DAY 4 — Data Preprocessing & Model Training

### 🎯 Goal
Encode the target variable, split the dataset, scale features, and train a Logistic Regression model.

### ⚙️ Preprocessing Steps

```python
# Step 1: Encode target — B (Benign) = 0, M (Malignant) = 1
df['diagnosis'] = df['diagnosis'].map({'B': 0, 'M': 1})

# Step 2: Split features and labels
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# Step 3: Train/Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
```

| Split | Samples |
|-------|---------|
| Training Set | 455 |
| Testing Set | 114 |

### 🤖 Model Training

```python
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
```

> **Why Logistic Regression?**  
> Despite its name, Logistic Regression is a powerful linear classifier well-suited for binary classification tasks. It is interpretable, fast to train, and works very well on linearly separable data like this dataset.

---

## 📅 DAY 5 — Model Evaluation & Results

### 🎯 Goal
Evaluate the trained model on unseen test data using multiple performance metrics.

### 🧪 Evaluation

```python
y_pred = model.predict(X_test_scaled)

print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))
```

### 📈 Results

| Metric | Benign (0) | Malignant (1) |
|--------|-----------|--------------|
| Precision | 0.96 | 1.00 |
| Recall | 1.00 | 0.93 |
| F1-Score | 0.98 | 0.96 |
| Support | 71 | 43 |

**Overall Accuracy: 97.37%** 🎯

### 🔲 Confusion Matrix

```
                  Predicted Benign    Predicted Malignant
Actual Benign           71                    0
Actual Malignant         3                   40
```

![Confusion Matrix](images/confusion_matrix.png)

### 💡 Interpretation
- **0 false positives** — The model never incorrectly flags a benign tumor as malignant.
- **3 false negatives** — 3 malignant tumors were missed. In a medical context, minimizing false negatives is critical and can be improved by tuning the classification threshold.

---

## ✅ Conclusion

Over 5 days, we successfully built a complete breast cancer prediction pipeline:

| Day | Task | Status |
|-----|------|--------|
| Day 1 | Project Setup & Data Loading | ✅ Done |
| Day 2 | Exploratory Data Analysis | ✅ Done |
| Day 3 | Data Cleaning & Visualization | ✅ Done |
| Day 4 | Preprocessing & Model Training | ✅ Done |
| Day 5 | Model Evaluation & Results | ✅ Done |

---

## 🚀 Next Steps

- [ ] Try **Random Forest** and **SVM** classifiers for comparison
- [ ] Perform **feature selection** to reduce dimensionality
- [ ] Apply **hyperparameter tuning** using GridSearchCV
- [ ] Lower the **decision threshold** to reduce false negatives (critical for medical diagnosis)

---

## 🛠️ How to Run Locally

### Prerequisites — Install `uv`
* **Windows (PowerShell)**:
  ```powershell
  irm https://astral.sh/uv/install.ps1 | iex
  ```
* **macOS / Linux**:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### Launch the Notebook
```bash
uv run --with jupyter --with pandas --with numpy --with scikit-learn --with matplotlib --with seaborn jupyter lab
```
Then open `Breast_Cancer_Prediction_test.ipynb` and run all cells!
