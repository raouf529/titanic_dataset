Titanic survived prediction:
This project builds a machine learning model to predict if the person survived from titanic disaster
using titanic dataset.

Dataset
Source: titanic Kaggle Dataset
11 features including:
    Passenger Class, Sex, Age, Siblings/Spouses Aboard, Parents/Children Aboard, Fare, etc.
Time Period: 1912 (Titanic disaster)
Tools & Libraries
Python 3
Scikit-Learn
Pandas, NumPy
Matplotlib / Seaborn
Joblib
Modeling Process

Preprocessing Pipeline:
for linear models:
Imputation of missing values
    Feature scaling
    log transformation for skewed features
    One-hot encoding for categorical features
    add some features(e.g. family size, age groups)
    drop some features (e.g. PassengerId, cabin)
    Model Selection: -linear models: logistic regression, SGDClassifier
    Hyperparameter tuning using GridSearchCV

for RandomForestClassifier:
    no feature scaling, log transformation
    One-hot encoding for categorical features
    add two features (e.g. title, has cabin)
    Hyperparameter tuning using GridSearchCV

Final model:
    i choose logistic regression since it performed better in terms of accuracy and interpretability compared to other models, and more balance between precision and recall.

threshold:
    to make precision and recall more balanced, a threshold of 0.61 was used for classification.

Evaluation:
    - Cross-validation was used to ensure the model's robustness, and compare with other models.(accuracy, f1-score, precision, recall, roc_auc)(after hyperparameter tuning)
        - Logistic Regression: 0.84, 0.79, 0.81, 0.77, 0.88 
        - Random Forest: 0.84, 0.78, 0.83, 0.73, 0.86
    - Model performance was evaluated using precision, recall, and F1-score, roc_auc.
    - Confusion matrix and ROC curve were plotted for better understanding of model performance.

Final model:
    Logistic Regression with balanced class weights and a threshold of 0.61 for classification.
    The model achieved an F1-score of 0.89, precision of 0.89, recall of 0.89, and ROC AUC of 0.95.

Saved Models:
    - Logistic Regression model was saved using Joblib for future predictions.
    - Random Forest model was also saved for comparison purposes.
    - Both models can be loaded and used for making predictions on new data.

Usage
    To use the saved model for predictions on new data:

    1. Load the saved model and threshold.
    2. Preprocess your new data using the same pipeline as during training.
    3. Use the model to predict probabilities.
    4. Apply the threshold to get final predictions.

    ```python
    import joblib
    import json
    import pandas as pd

    # Load the trained model
    model = joblib.load('titanic_survival_model.pkl')

    # Load the threshold value
    with open('model_metadata.json', 'r') as f:
        metadata = json.load(f)
    threshold = metadata['optimal_threshold']

    # Preprocess your new data (replace with your actual preprocessing steps)
    # new_data = preprocess_function(raw_new_data)

    # Predict probabilities
    probabilities = model.predict_proba(new_data)[:, 1]

    # Apply threshold to get binary predictions
    predictions = (probabilities >= threshold).astype(int)
    ```

    Replace `new_data` with your preprocessed DataFrame. Make sure to use the same preprocessing steps as during training.
