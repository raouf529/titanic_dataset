# Titanic Survival Prediction

## Overview
Predict whether a passenger survived the Titanic disaster using machine learning.

## Dataset
- Source: [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic)
- 11 features including Passenger Class, Sex, Age, Siblings/Spouses, Parents/Children, Fare, etc.

## features engineering and missing values handling:
- Created new feature "family_size" by combining "SibSp" and "Parch".
- extract title from name and create new feature "title"
- Imputed missing values in "Age" using median age based on "title"
- Imputed missing values in "Fare" using median
- Imputed missing values in "Embarked" using mode
- extract first letter of "Cabin" and create new feature "cabin_letter" , then impute missing values with "N", and add missing flag "cabin_missing" and delete "Cabin" column
- create "Age-bin" feature by binning "Age" into 5 equal-width bins, which improve model performance although it is correlated to "Age" feature
- replace "Ticket" by occurence of each ticket
- One hot encode categorical features
- Scale numerical features using StandardScaler for logistic regression

## Models and Evaluation
- using cross-validation to evaluate models on training set, and then select the best model to make predictions on test set and submit to kaggle
- check accuracy, precision, recall anf F1 score for each model
- Evaluated models: Decision Tree, Random Forest, AdaBoosting,  Gradient Boosting, XGBoosting, Logistic Regression and Stacking
- Fine tuned Gradient Boosting and Logistic Regression using Grid Search
- Best model in training set is Gradient Boosting, but best model in test set is Logistic Regression, which achieve 0.7799 accuracy in kaggle, and it is the best score among all my models, although it is not the best model in training set, which shows that it has better generalization ability than other models.

## possible improvements:
- try more models like SVM, KNN, etc.
- try more feature engineering techniques like feature selection, feature extraction, etc.
- try more hyperparameter for tree based models and stacking model

