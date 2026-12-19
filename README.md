# Udacity Project: Finding Donors for CharityML

Complete submission for **Udacity — Introduction to Machine Learning with PyTorch** (`nd229/cd0025`, Course 2: Supervised Learning).

## Project Overview

CharityML is a fictitious charity organization in Silicon Valley seeking to identify individuals most likely to donate by predicting whether a person earns **more than $50,000 annually** using 1994 U.S. Census data (45,222 records, 13 original demographic features, 103 features after preprocessing and one-hot encoding).

Because CharityML wants to minimize wasted outreach to non-donors, model selection and hyperparameter tuning optimize the precision-weighted **F-beta score ($\beta = 0.5$)** alongside overall **Accuracy**.

## Repository Structure

```
finding_donors/
├── finding_donors.ipynb    # Fully executed notebook (all code cells + Q1–Q8 answers)
├── report.html             # HTML export of finding_donors.ipynb
├── visuals.py              # Udacity visualization helper (unmodified)
├── census.csv              # UCI Adult Census dataset (45,222 rows)
└── project_description.md  # Project background and feature reference
```

## Key Results

| Model / Stage | Testing Accuracy | Testing F-score ($\beta = 0.5$) | Notes |
| :--- | :---: | :---: | :--- |
| **Naive Predictor** (always `>50K`) | 0.2478 | 0.2917 | Benchmark (11,208 `>50K` / 45,222 total = 24.78%) |
| **LogisticRegression** (100% train) | 0.8417 | 0.6826 | Fast linear baseline (train ~1.56s, pred ~0.03s) |
| **RandomForestClassifier** (100% train) | 0.8423 | 0.6813 | Overfits training subset (train ~3.19s, pred ~0.23s) |
| **GradientBoostingClassifier** (default) | 0.8630 | 0.7395 | Best initial model (train ~4.31s, pred ~0.02s) |
| **GradientBoostingClassifier (GridSearchCV)** | **0.8706** | **0.7516** | Best params: `learning_rate=0.05`, `max_depth=5`, `n_estimators=300` |
| **Reduced Model (Top 5 features only)** | 0.8590 | 0.7252 | 91.27% cumulative importance; 4.7x faster training (4.42s vs 20.73s) |

### Top 5 Most Important Features
1. `marital-status_ Married-civ-spouse` (0.3940)
2. `education-num` (0.2017)
3. `capital-gain` (0.2000)
4. `capital-loss` (0.0627)
5. `age` (0.0543)

## Environment
- Python 3.13.5 (`scikit-learn` 1.9.1, `pandas` 3.0.6, `numpy` 2.5.5, `matplotlib` 3.11.2, `seaborn` 0.13.2)
