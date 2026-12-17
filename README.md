
# Student Performance Prediction Using Machine Learning

## 1. Project Overview

This project predicts student academic performance using Machine Learning algorithms.

The project uses student information to predict final mathematics grades and classify students into Pass or Fail categories.

## 2. Objectives

- Analyze student performance data.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess the dataset.
- Train multiple Machine Learning algorithms.
- Compare model performance.
- Predict student final grades.
- Classify students into Pass or Fail.
- Build an interactive prediction application.

## 3. Dataset

Dataset: UCI Student Performance Dataset

File: student-mat.csv

Number of Records: 395

Number of Columns: 33

Target Variable: G3 (Final Grade)

Passing Grade: 10 or above.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 5. Exploratory Data Analysis

The following visualizations were created:

- Final Grade Distribution
- Study Time vs Final Grades
- Previous Grades vs Final Grades
- Correlation Heatmap

## 6. Machine Learning Algorithms

### Regression Algorithms

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression

### Classification Algorithm

Random Forest Classifier

The classification model predicts whether a student passes or fails.

## 7. Regression Model Evaluation

| Model | MAE | MSE | RMSE | R2 Score |
|---|---:|---:|---:|---:|
| Linear Regression | 1.65 | 5.66 | 2.38 | 0.72 |
| Decision Tree | 1.36 | 6.09 | 2.47 | 0.70 |
| Random Forest | 1.16 | 3.80 | 1.95 | 0.81 |

Random Forest achieved the best results among the three models in this test run.

## 8. Classification Evaluation

The classification model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve
- ROC-AUC Score

## 9. Application

An interactive web application was developed using Streamlit.

Application features:

- Enter student information.
- Predict final mathematics grade.
- Predict Pass or Fail.
- Display estimated pass probability.

## 10. How to Run the Project

Install the required libraries:

pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib

Run the application:

streamlit run app.py

## 11. Project Conclusion

This project demonstrates how Machine Learning can be used to analyze and predict student academic performance.

Three regression algorithms were compared, and Random Forest achieved the best performance in the current test run, with an R2 score of 0.81.

A separate classification model was also developed to predict student Pass or Fail outcomes.

The project provides an interactive application for making student performance predictions.
