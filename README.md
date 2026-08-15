# 🎓 Student Performance Predictor

A machine learning project that predicts a student's final academic performance using academic, study, attendance, health, and lifestyle factors.

## 📌 Project Overview

This project uses a Machine Learning model to predict a student's final grade (`G3`) based on information such as:

- Study time
- Previous failures
- Absences
- Health
- Family educational support
- Internet access
- Social activities
- Previous grades (`G1` and `G2`)

The project uses a **Random Forest Regressor** to make the prediction.

## 📊 Dataset

The project uses the Student Performance Dataset containing information about students and their academic performance.

The dataset contains:

- **395 students**
- **33 columns**

The target variable is:

`G3` — final grade.

## 🤖 Machine Learning Process

The project follows these steps:

1. Load the dataset using Pandas
2. Select relevant features
3. Separate features (`X`) and target (`y`)
4. Convert categorical data into numerical form
5. Split the data into 80% training and 20% testing
6. Train a Random Forest Regression model
7. Predict final grades
8. Evaluate model performance
9. Analyze feature importance
10. Predict the final grade for a new student

## 📈 Model Performance

The current model achieved:

- **Mean Absolute Error (MAE): 1.13**
- **Mean Squared Error (MSE): 3.39**
- **R² Score: 0.83**

The R² score indicates that the model explains a substantial portion of the variation in final grades on the test data.

## 🔍 Important Features

The model found that the most influential features included:

- G2 — previous grade
- Absences
- Health
- G1 — previous grade
- Going out
- Study time
- Previous failures

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest
- Machine Learning

## ▶️ How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
