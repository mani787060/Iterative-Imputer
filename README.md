# Iterative Imputer in Machine Learning

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Iterative%20Imputer-orange)](https://scikit-learn.org/stable/modules/impute.html)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple)](https://pandas.pydata.org/)
[![Status](https://img.shields.io/badge/Project-Learning%20%26%20Implementation-brightgreen)]()

## 📌 Project Overview

Missing values are a common problem in real-world datasets. Choosing an appropriate imputation technique is important because the way missing values are handled can influence the quality of data analysis and machine learning models.

This project demonstrates **Iterative Imputation**, a model-based technique available through Scikit-learn's `IterativeImputer`.

Unlike simple statistical methods such as mean or median imputation, Iterative Imputation estimates missing values by modeling each incomplete feature using the other available features. It repeatedly updates these estimates through a sequence of predictive models.

The project uses the **50 Startups dataset** to explore missing-value handling, model-based estimation, and the effect of imputation on numerical data.

## 🎯 Project Objectives

- Understand the concept and working mechanism of Iterative Imputation.
- Explore how predictive models can estimate missing values.
- Implement Scikit-learn's `IterativeImputer`.
- Understand the relationship between features during imputation.
- Examine how imputation affects feature distributions.
- Understand the differences between Iterative Imputation and simpler imputation techniques.
- Learn preprocessing considerations when preparing data for machine learning.

## 📂 Repository Structure

```text
Iterative-Imputer/
│
├── 50_Startups.csv
├── Iterative-Imputer.ipynb
└── README.md
```

## 📊 Dataset Description

**Dataset:** `50_Startups.csv`

The dataset contains information about startup businesses, including commonly used attributes such as:

| Feature | Description |
|---|---|
| R&D Spend | Research and development expenditure |
| Administration | Administration expenditure |
| Marketing Spend | Marketing expenditure |
| State | State associated with the startup |
| Profit | Startup profit |

The dataset provides an opportunity to explore relationships between numerical business features.

**Important:** `IterativeImputer` is designed for numerical data. Categorical columns, such as `State`, need suitable encoding or separate preprocessing before they can be included in a numerical imputation workflow.

## 🧠 What Is Iterative Imputation?

Iterative Imputation is a multivariate imputation technique that estimates missing values using relationships among multiple features.

Instead of calculating a single replacement value for a column, it uses predictive modeling to estimate missing entries.

For example, suppose a dataset contains:

| R&D Spend | Administration | Marketing Spend |
|---:|---:|---:|
| 100000 | 120000 | 200000 |
| 150000 | NaN | 250000 |
| 200000 | 180000 | NaN |

An iterative imputation approach can use the available values in other features to estimate the missing entries.

The estimates are updated over multiple rounds until the stopping condition is reached or the maximum number of iterations is completed.

## ⚙️ How Iterative Imputer Works

The general process can be understood through the following steps:

1. **Initial Imputation:** Missing values are initially filled using a simple strategy, such as the mean.
2. **Feature Selection:** A feature containing missing values is selected as the target.
3. **Model Training:** A predictive estimator is trained using the other available features.
4. **Missing Value Prediction:** The trained estimator predicts the missing values in the selected feature.
5. **Repeated Updates:** The process continues across incomplete features in successive rounds.
6. **Stopping Condition:** The process stops when the convergence tolerance is reached or the maximum iteration limit is exceeded.

<details>
<summary>Conceptual workflow</summary>

```text
Original Dataset
       |
       v
Identify Missing Values
       |
       v
Initial Imputation
       |
       v
Select an Incomplete Feature
       |
       v
Train a Predictive Model
       |
       v
Estimate Missing Values
       |
       v
Repeat Across Features
       |
       v
Check Stopping Condition
       |
       v
Imputed Dataset
```

</details>

## 📖 Concepts Covered

- Missing Value Analysis
- Univariate and Multivariate Imputation
- Iterative Imputation
- Predictive Modeling
- Feature Relationships and Correlation
- Numerical Data Preprocessing
- Convergence and Iteration
- Data Distribution Analysis
- Scikit-learn Imputation Techniques
- Data Leakage Prevention

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Iterative imputation and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mani787060/Iterative-Imputer.git
cd Iterative-Imputer
```

### 2. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install the required libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Iterative-Imputer.ipynb` to explore the implementation.

## 💻 Implementation Guide

The following example illustrates the general Scikit-learn workflow. It is a reference implementation, not a claim that every parameter or code cell is identical to the notebook.

### Step 1: Import the required libraries

```python
import pandas as pd
import numpy as np

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
```

The experimental import enables the `IterativeImputer` functionality in Scikit-learn versions where it is still marked experimental.

### Step 2: Load the dataset

```python
df = pd.read_csv("50_Startups.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())
```

### Step 3: Select numerical features

```python
numerical_data = df.select_dtypes(include=np.number)
```

Categorical columns should be handled separately or encoded appropriately if they are needed in the imputation process.

### Step 4: Apply Iterative Imputation

```python
imputer = IterativeImputer(
    max_iter=10,
    random_state=42
)

imputed_data = imputer.fit_transform(numerical_data)

imputed_df = pd.DataFrame(
    imputed_data,
    columns=numerical_data.columns,
    index=numerical_data.index
)

print(imputed_df.isnull().sum())
```

### Step 5: Inspect the results

```python
print(imputed_df.head())
print(imputed_df.isnull().sum())
```

The resulting dataset can be inspected to verify that the selected numerical features no longer contain missing values.

## ⚖️ Important Parameters of IterativeImputer

| Parameter | Description |
|---|---|
| `estimator` | Predictive model used to estimate missing values. |
| `max_iter` | Maximum number of imputation rounds. |
| `tol` | Tolerance used to determine convergence. |
| `initial_strategy` | Strategy used for initial missing-value replacement. |
| `imputation_order` | Determines the order in which features are imputed. |
| `skip_complete` | Controls whether features without missing values are skipped during fitting. |
| `add_indicator` | Adds missingness indicators for features that had missing values during fitting. |
| `random_state` | Controls randomness where applicable. |

By default, Scikit-learn uses `BayesianRidge` as the estimator. Other suitable estimators can also be selected depending on the dataset and the problem.

## 📊 Iterative Imputation vs. Traditional Imputation

| Aspect | Mean/Median Imputation | Iterative Imputation |
|---|---|---|
| Approach | Uses a statistical summary | Uses predictive modeling |
| Feature relationships | Does not directly model relationships | Uses other features to estimate missing values |
| Complexity | Simple and fast | More computationally demanding |
| Model dependency | No predictive estimator required | Requires a predictive estimator |
| Suitable data | Numerical features | Primarily numerical features |
| Main consideration | May reduce variability | Depends on model assumptions and data quality |

Neither technique is universally better. The appropriate method should be selected based on the dataset and validated using a suitable evaluation strategy.

## 🔍 Key Observations

- Iterative Imputation uses information from other features to estimate missing entries.
- Its estimates depend on the predictive estimator and the relationships present in the data.
- It can be useful when numerical features contain meaningful relationships.
- Repeated model fitting makes it more computationally demanding than simple imputation.
- The imputed values are estimates, not necessarily the original missing values.
- Distribution changes should be checked before using the transformed data for further analysis.

## ⚠️ Limitations and Considerations

- **Computational Cost:** Repeated model fitting can be slower than mean or median imputation.
- **Model Assumptions:** The quality of imputation depends on the selected estimator and its assumptions.
- **Missingness Pattern:** Performance can vary depending on why and how values are missing.
- **Outliers:** Extreme values can influence model-based estimates.
- **Categorical Features:** Categorical data requires appropriate encoding or separate handling.
- **Convergence:** The algorithm may reach its maximum iteration limit without satisfying the convergence tolerance.
- **Uncertainty:** Standard Iterative Imputation generally returns point estimates and does not automatically account for all uncertainty in missing values.

## ✅ Best Practices

1. Analyze missing-value percentages and patterns before selecting an imputation method.
2. Select appropriate numerical features for the imputation process.
3. Handle categorical variables using suitable preprocessing techniques.
4. Split training and testing data before fitting an imputer in a predictive machine learning workflow.
5. Fit the imputer only on training data and use the fitted imputer to transform validation and test data.
6. Use Scikit-learn Pipelines to help prevent data leakage during cross-validation.
7. Compare different imputation strategies using suitable evaluation metrics.
8. Inspect feature distributions before and after imputation.

## 🏁 Conclusion

Iterative Imputation is an important model-based technique for handling missing numerical values in machine learning datasets.

By estimating missing entries through predictive models, it can make use of relationships between features instead of relying only on individual column statistics.

However, its effectiveness depends on the quality of the data, the estimator, and the preprocessing strategy. It should be evaluated against simpler alternatives rather than assumed to be the best solution in every situation.

This project provides a practical introduction to Iterative Imputation using Python, Pandas, and Scikit-learn.

## 🔗 Repository

Explore the complete implementation and dataset:

**[Iterative Imputer – GitHub Repository](https://github.com/mani787060/Iterative-Imputer)**

## 👨‍💻 Author

**Mani Ratan**

- GitHub: [@mani787060](https://github.com/mani787060)
- LinkedIn: [Mani Ratan](https://www.linkedin.com/in/mani-ratan-159963289/)

---

⭐ If you find this project useful for learning machine learning preprocessing techniques, consider giving the repository a star.
