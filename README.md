# Customer segmentation and segment prediction

A data mining project on the German credit dataset: 10 features covering age, sex, job, housing, saving and checking accounts, credit amount, loan duration and purpose.

## What it does

1. EDA: distributions, correlation matrix, missing values.
2. Preprocessing: log transforms for skewed features, imputation, encoding, scaling.
3. K-Means: elbow method and silhouette scores for k = 2 to 6. k = 4 wins with a silhouette of 0.409.
4. Cluster profiling: average age, credit amount and duration per cluster, then a business label for each segment.
5. Segment prediction: a logistic regression that assigns a customer to one of the four segments. 5-fold cross-validation, mean accuracy 0.9625, test accuracy 0.96, macro F1 0.97, plus a bias and variance decomposition.

## Segments

| Cluster | Label | Avg age | Avg credit | Avg duration (months) |
|---|---|---|---|---|
| 0 | Mid-Age Moderate Borrowers | 35.99 | 2,515 | 19.5 |
| 1 | High-Value Long-Term Borrowers | 34.88 | 5,483 | 31.3 |
| 2 | Older Conservative Borrowers | 47.49 | 1,817 | 12.7 |
| 3 | Young Low-Credit Borrowers | 27.05 | 1,676 | 13.8 |

## Files

- `data_mining_project.ipynb`: the full analysis.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn missingno
jupyter notebook data_mining_project.ipynb
```

The notebook reads `/content/german_credit_data.csv`, so point it at the dataset on your machine (German Credit dataset on Kaggle).

## Note

The classifier predicts segment membership, not credit default. Single dataset, teaching project.
