# Credit Card Fraud Detection on Highly Imbalanced Data

Fraud is rare but costly, and blocking legitimate customers by mistake is costly too. Which model should flag fraudulent transactions when only 0.17% of them are fraud, without disrupting legitimate customers? This project compares a logistic regression baseline against Random Forest and XGBoost, tuning decision thresholds on a validation set to keep the test evaluation unbiased.

### Tools
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBOOST-blue?style=for-the-badge)

**Focus:** Fraud Detection · Imbalanced Classification · Threshold Tuning · EDA

## Key Questions
1. How much does class imbalance affect a linear baseline, and does class weighting fix it?
2. Do tree-based ensembles (Random Forest and XGBoost) detect fraud better than logistic regression?
3. Which model offers the best balance between detected fraud and false alarms on unseen data?
4. Do fraudulent transactions differ from legitimate ones in amount or timing?

## Methodology
The dataset has no missing values or data type inconsistencies. It contains 284,807 transactions, including 492 fraudulent cases (0.17%) and 1,081 duplicate rows (0.38%). The duplicates were kept: most features are PCA components, so there is no clear basis for treating them as errors, and their share is too small to materially distort training. Accuracy was set aside as a primary metric because predicting every transaction as legitimate would already reach 99.83%. Models are evaluated using precision, recall, F1 score, confusion matrices, and PR-AUC, which avoids inflation from true negatives in the majority class.

All features (`Time`, `Amount`, and `V1`–`V28`) were scaled with a `StandardScaler` fit on the training split only. `V1`–`V28` have means near zero but standard deviations ranging from roughly 0.33 to 1.96, which would affect regularization penalties unevenly.

The modeling workflow has three stages: a logistic regression baseline (standard and class-weighted); a validation split used to select F1-optimal thresholds for Random Forest and XGBoost and to explore XGBoost hyperparameters (`scale_pos_weight`, `max_depth`, and `learning_rate`); and a single final evaluation on the test set (98 fraudulent transactions).

## Key Insights

**1. Class weighting trades precision for recall; it does not improve ranking quality.**
The class-weighted logistic regression increased recall from 0.63 to 0.92 but dropped precision from 0.83 to 0.06, producing 1,390 false alarms (versus 13 for the standard baseline). Both models achieved similar PR-AUC (0.7442 standard vs. 0.7204 class-weighted), indicating comparable ranking ability with a much more aggressive operating point.

**2. Random Forest outperformed the tuned XGBoost on unseen data, and both clearly outperformed the logistic regression baseline.**

| Metric (test set) | Random Forest | Tuned XGBoost |
|---|---|---|
| Precision | 0.93 | 0.87 |
| Recall | 0.85 | 0.83 |
| PR-AUC | 0.8727 | 0.8530 |
| Frauds detected (of 98) | 83 | 81 |
| False alarms | 6 | 12 |

Random Forest cut false alarms in half compared with the tuned XGBoost model, and its PR-AUC advantage comes mainly from holding higher precision at recall levels above roughly 0.75. Both tree-based models also ranked transactions better than the logistic regression baseline (PR-AUC of 0.8727 and 0.8530 vs. 0.7442), answering the second key question. PR-AUC is threshold-independent, so this comparison is fair even though the baseline's threshold was selected on the test set.

**3. Fraud amounts stay below the highest legitimate values, while `Time` is limited to a ~48-hour window.**
Fraudulent transactions in the dataset reach up to $2,125.87, whereas legitimate transactions go up to $25,691.16, with medians below $22 in both groups, making amount alone a weak separator. Because `Time` measures elapsed seconds across roughly two days rather than calendar timestamps, timing analysis is limited to short-term elapsed windows and cannot capture multi-day or weekly cycles.

## Recommendations
1. **Use Random Forest with its validation-selected threshold as the final model.** It leads on precision, recall, and PR-AUC on the test set (Insight 2).
2. **Tune decision thresholds on validation data rather than relying solely on class weights.** Class weighting alone shifted the linear baseline to 1,390 false alarms (Insight 1).
3. **Avoid rule-based blocking on transaction amount alone.** The overlap in everyday spending ranges (fraud up to $2,125.87) suggests that an amount-based rule would be a weak filter on its own (Insight 3).
   
## Limitations
- The test set contains only 98 fraudulent transactions, so modest metric differences between models may reflect sampling variance.
- The final XGBoost candidate was designed after inspecting validation results, so it reflects iterative experimentation rather than an exhaustive search.
- The logistic regression baseline selected its threshold on the test set, so its precision, recall, and F1 score may be optimistic compared with the other models. PR-AUC is threshold-independent and directly comparable.
- `Time` records seconds since the first transaction (~48 hours in total), which prevents day-of-week or calendar-based analysis.

## Data Dictionary
- `Time`: seconds elapsed since the first transaction in the dataset
- `V1`–`V28`: PCA components
- `Amount`: transaction amount
- `Class`: target variable (`0` = legitimate, `1` = fraud)

## How to Reproduce

```bash
git clone https://github.com/sgcuervo/credit-card-fraud-detection

cd credit-card-fraud-detection

pip install -r requirements.txt

jupyter notebook credit-card-fraud-detection.ipynb
```
