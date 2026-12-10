# Machine Failure Risk and Maintenance Decision System

Predicts the probability that a machine fails and recommends whether to maintain it,
based on the cost of maintenance versus the cost of failure.

**Dataset:** AI4I 2020 Predictive Maintenance (UCI), 10,000 rows, about 3.4% failures. The data is synthetic.

## What it does

- Failure probability from operating readings
- Cost analysis: maintain when `probability x failure cost > maintenance cost`
- SHAP explanation for every prediction
- Comparison of 8 models with cross-validation

## Method

1. EDA: class imbalance, distributions, correlations.
2. Removed TWF, HDF, PWF, OSF, RNF from the features because they leak the target.
3. Feature engineering: `temp_diff = process temp - air temp`, `power = torque x rpm x 2pi / 60`.
4. Stratified 80/20 split. Models compared with stratified 5-fold CV on PR-AUC.
5. Decision threshold chosen by cross-validation on the training set, then applied once to the test set.

## Results

| Model | CV PR-AUC |
|---|---|
| GradBoost | 0.885 |
| RandomForest | 0.870 |
| LightGBM | 0.861 |
| XGBoost | 0.822 |
| DecisionTree | 0.755 |
| SVM | 0.694 |
| KNN | 0.517 |
| LogReg | 0.484 |

Random Forest overfitting check: CV 0.866 +/- 0.027 versus test 0.855.

With failure cost 20x maintenance cost (1,000 vs 20,000), GradBoost at threshold 0.03 costs
255,000 on the test set versus 1,360,000 with no maintenance (about 81% saving).
The top three models are within one missed failure of each other, so the ranking among them is not significant.

Sensitivity of the saving to the cost ratio: 62.9% (5x), 73.5% (10x), 81.2% (20x), 88.7% (50x).

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Synthetic data. The engineered features match the rules used to generate the failures, so real-world performance will be lower.
- Cost values are assumptions.
- One train/test split with only 68 failures in the test set.
