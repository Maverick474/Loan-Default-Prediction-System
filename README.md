# Loan Default Prediction Using XGBoost

A machine learning project that predicts whether a borrower is likely to default on a loan using an **XGBoost gradient-boosted decision tree classifier**. The project is implemented in Jupyter notebooks and covers dataset preprocessing, model training, prediction, and evaluation.

## Project Overview

The classifier uses borrower **income**, **age**, and **loan amount** as input features to predict the binary `default` target:

- `0` — No loan default
- `1` — Loan default

XGBoost combines multiple decision trees in a boosting process, where trees are built sequentially to improve the model's predictions.

## Project Workflow

1. **Explore and preprocess the data** in `data_preprocessing.ipynb`.
2. Check data types, missing values, duplicate rows, and summary statistics.
3. Fill missing values in the `age` column with its median.
4. Remove the identifier column (`clientid`) because it is not used as a predictive feature.
5. Remove records with non-positive ages.
6. Save the cleaned dataset as `cleaned_loan_dataset.csv`.
7. Load the cleaned data in `loan_deafult_prediction.ipynb`, separate the features from the target, and create a stratified train/test split.
8. Train the XGBoost classifier and evaluate its predictions using a confusion matrix, classification metrics, and five-fold cross-validation.

## Dataset

The notebooks expect an input file named `original.csv` in the project directory. The preprocessing notebook writes `cleaned_loan_dataset.csv`, which is then read by the model-training notebook.

The inspected dataset contains these columns:

| Column | Description |
|---|---|
| `clientid` | Client identifier; removed during preprocessing |
| `income` | Borrower's income |
| `age` | Borrower's age |
| `loan` | Loan amount |
| `default` | Target label: `0` (no default) or `1` (default) |

The original dataset has 2,000 records. The preprocessing notebook fills 3 missing `age` values using the median and filters out records where `age` is not positive, leaving 1,997 records. The cleaned target distribution is 1,714 non-default records and 283 default records.

> **Dataset availability:** The notebooks were provided for this README, but the CSV dataset files were not included. Add `original.csv` to the repository (subject to its data-use licence and privacy requirements) before running the notebooks.

## Model

The project uses `XGBClassifier` with the following parameters from the training notebook:

| Parameter | Value |
|---|---:|
| `max_depth` | `3` |
| `n_estimators` | `100` |
| `learning_rate` | `0.05` |
| `subsample` | `0.8` |
| `colsample_bytree` | `0.8` |
| `reg_alpha` | `1` |
| `reg_lambda` | `1` |
| `random_state` | `42` |

The data is split into training and testing sets using an 80/20 split, `random_state=42`, and stratification on the target label.

## Results

The training notebook records the following evaluation results:

| Metric | Result |
|---|---:|
| Test accuracy | **97.50%** |
| Precision (default class) | **89.83%** |
| Recall (default class) | **92.98%** |
| F1-score (default class) | **91.38%** |
| Average 5-fold cross-validation accuracy | **98.50%** |

The notebook also reports training accuracy of **99.31%** and test accuracy of **97.50%**. It plots a confusion matrix and checks performance using five-fold cross-validation.

## Tech Stack

- Python
- Pandas
- scikit-learn
- XGBoost
- Matplotlib
- Jupyter Notebook

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Install dependencies

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the required packages:

```bash
pip install pandas scikit-learn xgboost matplotlib jupyter
```

### 3. Add the dataset

Place the source dataset in the project directory and name it `original.csv`. The file should contain the columns listed in the Dataset section, including the `default` target column.

### 4. Run the notebooks in order

Start Jupyter:

```bash
jupyter notebook
```

Run these notebooks in sequence:

1. `data_preprocessing.ipynb` — creates `cleaned_loan_dataset.csv`.
2. `loan_deafult_prediction.ipynb` — trains the XGBoost model and evaluates its predictions.

Make sure both CSV files are saved in the same directory as the notebooks, or update the file paths in the notebook code.

## Notes and Limitations

- This repository contains a notebook-based training and evaluation workflow; the provided code does not include a deployed web application or prediction API.
- The reported scores are the results recorded in the notebooks and may vary if the dataset, package versions, or model settings change.
- The current preprocessing notebook calculates the age median and filters invalid ages before the train/test split. For a more rigorous evaluation on new data, consider moving preprocessing into a scikit-learn `Pipeline` so learned preprocessing steps are fitted only on the training data.
- Loan-default predictions should be treated as decision-support outputs, not as the sole basis for lending decisions. Real-world use requires representative data, fairness and bias evaluation, calibration, monitoring, and domain review.

## Repository Structure

```text
.
├── data_preprocessing.ipynb
├── loan_deafult_prediction.ipynb
├── original.csv                  # Input dataset (add locally)
├── cleaned_loan_dataset.csv      # Generated by preprocessing
└── README.md
```
