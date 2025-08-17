# Titanic Survival Prediction

## Overview
Predict whether a passenger survived the Titanic disaster using machine learning.

## Dataset
- Source: [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic)
- 11 features including Passenger Class, Sex, Age, Siblings/Spouses, Parents/Children, Fare, etc.

## Tools & Libraries
Python 3, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib

## Preprocessing
### For Linear Models
- Imputation:
  - Numeric: Median
  - Categorical: Most frequent
- Scaling: StandardScaler
- Log transformation: `Fare`, `Age` (due to skewness > 1)
- One-hot encoding for categorical variables
- Added features: `family_size`, `age_group`
- Dropped: `PassengerId`, `Cabin`

### For RandomForestClassifier
- No scaling/log transform
- One-hot encoding
- Added: `Title`, `Has_Cabin`

## Model Selection & Hyperparameter Tuning
- Logistic Regression, SGDClassifier, RandomForestClassifier
- GridSearchCV with 5-fold cross-validation

## Evaluation
| Model | Accuracy | F1 | Precision | Recall | ROC AUC |
|-------|----------|----|-----------|--------|---------|
| Logistic Regression | 0.84 | 0.77 | 0.79 | 0.77 | 0.88 |
| Random Forest | 0.84 | 0.78 | 0.83 | 0.73 | 0.86 |

Threshold tuning: Optimal at 0.65 → Balanced precision/recall.

## Usage
```python
import joblib, json, pandas as pd

model = joblib.load('titanic_survival_model.pkl')
with open('model_metadata.json') as f:
    threshold = json.load(f)['optimal_threshold']

# Preprocess new data (see `preprocessing.py`)
probabilities = model.predict_proba(new_data)[:, 1]
predictions = (probabilities >= threshold).astype(int)
