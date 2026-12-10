# Learning Habits or Learning Shortcuts? Predicting Student Productivity from Digital Distraction with Linear Regression and Random Forest on Synthetic Data

CPCS-433 Machine Learning course project, Faculty of Computing and Information Technology, King Abdulaziz University (Fall 2026).

**Team:** Raghad Talaat Abushareb, Raghad Ziad Alagal, Dana Nawaf Allohaibi, Ghadi Khalid Alghamdi

## Overview

This project predicts a continuous **student productivity score** from academic, lifestyle and digital-behavior features, and compares two regression models trained on the same data split:

- **Linear Regression** (Raghad Ziad, Ghadi)
- **Random Forest Regressor** (Raghad Talaat, Dana)

While analyzing the data, we found that `productivity_score` is computed exactly from six input features by a weighted formula followed by min-max scaling. We therefore run two experiments to measure target leakage, plus an ablation study:

| Experiment | Features |
|---|---|
| A | All 16 features |
| B | All features except `focus_score` and `final_grade` (14 features) |
| Ablation | Each Experiment A feature removed one at a time |

## Dataset

[Student Productivity and Digital Distraction Dataset](https://www.kaggle.com/datasets/sehaj1104/student-productivity-and-digital-distraction-dataset) (Kaggle, synthetic, 20,000 records, 18 columns). The notebooks download it automatically with `kagglehub`.

## Repository structure

```
notebooks/
  01_Data_Analysis_shared.ipynb   Data inspection, train/test split, correlation and leakage analysis
  02_Linear_Regression.ipynb      Linear Regression, Experiments A and B
  03_Random_Forest.ipynb          Random Forest with GridSearchCV, Experiments A and B
  04_Ablation_Study.ipynb         Feature ablation for both models
data/
  split_ids.csv                   Train/test assignment of each student (80/20, created in notebook 01)
  feature_sets.json               Feature lists for Experiments A and B (created in notebook 01)
results/
  linear_regression/              Metrics, permutation importance, figures
  random_forest/                  Metrics, best hyperparameters, permutation importance, figures
  ablation/                       Ablation table and figure (training CV and test, both models)
```

## How to run

1. Open a notebook in [Google Colab](https://colab.research.google.com) (File → Upload notebook).
2. Run all cells (Runtime → Run all).
3. When the upload cell asks, choose `data/split_ids.csv` and `data/feature_sets.json`. Every model notebook uses these two files, so all models are trained and tested on exactly the same students and features.

Notebook 01 creates the two data files and must be run first if you want to regenerate them. Notebooks 02–04 are independent of each other.

Approximate run times on Colab (CPU): notebook 03 about 75 minutes (grid search over 16 configurations with 10-fold CV, for two experiments); notebook 04 about 15 minutes; the others a few minutes.

Random seed: `random_state = 42` throughout.

## Main results (test set, 4,000 students)

| Model | Experiment | R² | RMSE | MAE |
|---|---|---|---|---|
| Linear Regression | A | 1.0000 | 0.0029 | 0.0025 |
| Linear Regression | B | 0.8376 | 6.4682 | 5.5968 |
| Random Forest | A | 0.9755 | 2.51 | 1.98 |
| Random Forest | B | 0.8203 | 6.80 | 5.79 |

Ablation study (drop in R² when one feature is removed; mean of 10-fold CV on the training set, and test set):

| Removed feature | LR (train CV) | LR (test) | RF (train CV) | RF (test) |
|---|---|---|---|---|
| study_hours_per_day | 0.543 | 0.544 | 0.544 | 0.548 |
| focus_score | 0.166 | 0.162 | 0.159 | 0.156 |
| sleep_hours | 0.117 | 0.115 | 0.108 | 0.107 |
| phone_usage_hours | 0.111 | 0.114 | 0.102 | 0.104 |
| stress_level | 0.037 | 0.037 | 0.027 | 0.028 |
| attendance_percentage | 0.031 | 0.031 | 0.022 | 0.022 |
| each of the other 10 features | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |

Among the digital-use features, only total phone usage contributes to the productivity score in this dataset; social media, YouTube and gaming hours have no effect.
