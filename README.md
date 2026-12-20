# Blood Bank Demand Prediction and Management System

## Project Overview
This project uses Machine Learning to estimate blood demand based on historical blood usage, hospital admissions, population, donor availability, temperature and special events.

## Objectives
- Analyze blood demand-related data.
- Perform data preprocessing and exploratory data analysis.
- Train and compare multiple regression models.
- Predict estimated blood demand through an interactive web application.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models
1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. Gradient Boosting Regression

## Best Model
Linear Regression was selected based on the evaluation results.

- MAE: 17.02
- RMSE: 21.20
- R² Score: 92.77%

## Dataset
The project uses a synthetic educational dataset containing 1,827 records from 2020 to 2024.

## Application
The Streamlit application accepts user inputs and displays an estimated blood demand.

## Limitation
This is an academic demonstration using synthetic data. It does not predict individual blood groups and is not intended for real-world clinical or inventory decisions without validation using actual data.

## How to Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
