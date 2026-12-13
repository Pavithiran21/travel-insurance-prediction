# Travel Insurance Purchase Prediction

Predicting whether a customer of a tour & travels company will buy a travel insurance package, using Python
(pandas, seaborn, scikit-learn). Built as part of the upGrad × MentorMind Menternship
*"Predict if a customer is likely to buy travel insurance using R/Python"*.

**Author:** Pavithiran Ramaraj · [Portfolio](https://pavithiranramaraj.vercel.app) · [LinkedIn](https://www.linkedin.com/in/pavithiran-ramaraj)

## Repository contents

| File | What it contains |
|---|---|
| `01_EDA_Travel_Insurance.ipynb` | Data quality checks, noise cleaning, de-duplication analysis, univariate & bivariate EDA, correlations, outlier detection and treatment (Component 2) |
| `02_Model_Building_and_Evaluation.ipynb` | Feature engineering, stratified split, 5 models compared with cross-validation, hyperparameter tuning, test-set evaluation, threshold analysis, feature importance, customer segmentation (Component 3) |
| `requirements.txt` | Python dependencies |

## Dataset

101,000 rows × 9 columns: Age, Employment Type, GraduateOrNot, AnnualIncome, FamilyMembers, ChronicDiseases,
FrequentFlyer, EverTravelledAbroad and the target **TravelInsurance** (1 = bought). The notebooks download the
dataset from the MentorMind URL automatically; set `DATA_PATH` to use a local copy.

## Approach

1. **Cleaning** — whole-number and 0/1 columns contain small random noise (e.g. `0.0055` instead of `0`); these are
   rounded. Numeric features are in valid ranges, so no rows are removed; IQR capping is applied as a safeguard.
2. **De-duplication** — after cleaning, most rows are exact copies of a much smaller set of customer profiles.
   Duplicates are removed *before* the train/test split so the same customer never appears in both sets (prevents
   leakage and inflated scores).
3. **EDA findings** — annual income is by far the strongest driver of purchase; age has a U-shaped effect and family
   size a moderate one; the yes/no attributes show almost no difference in purchase rate.
4. **Modelling** — Dummy baseline, Logistic Regression, Decision Tree, Random Forest and Gradient Boosting in
   scikit-learn pipelines; 5-fold stratified CV; grid search on the ensembles optimising F1; evaluation on a 20%
   held-out test set with precision, recall, F1, ROC-AUC, confusion matrix and ROC curves.
5. **Interpretation** — permutation importance, logistic-regression coefficients, decision-threshold trade-off and
   High / Medium / Low purchase-likelihood customer segments.

## Results (held-out test set, 2,582 unique customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Gradient Boosting (tuned)** | **0.797** | **0.881** | 0.584 | **0.703** | **0.904** |
| Random Forest (tuned) | 0.745 | 0.723 | 0.615 | 0.665 | 0.869 |
| Decision Tree | 0.753 | 0.879 | 0.461 | 0.605 | 0.774 |
| Logistic Regression | 0.616 | 0.528 | 0.622 | 0.571 | 0.669 |
| Dummy (majority) | 0.589 | 0.000 | 0.000 | 0.000 | 0.500 |

Top features by permutation importance: AnnualIncome (0.26), Age (0.16), IncomePerMember (0.09), FamilyMembers (0.07).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook 01_EDA_Travel_Insurance.ipynb
jupyter notebook 02_Model_Building_and_Evaluation.ipynb
```

Or open either notebook in Google Colab (File → Upload notebook) and choose *Runtime → Run all*.
