# California House Price Prediction

## Overview
This project implements an end-to-end machine learning pipeline to predict housing prices using the California Housing Dataset. The project demonstrates a structured data science workflow, from data ingestion to model serialization.

## Workflow
1. **Data Loading & Understanding**: Inspection of dataset characteristics, features, and target variables.
2. **Data Cleaning**: Handling and verification of missing values and duplicate records. 
3. **Exploratory Data Analysis**: Visual analysis of feature distributions and target correlations.
4. **Feature Engineering**: Creation of derived metrics (e.g., Bedrooms_per_Room).
5. **Data Preprocessing**: Train/test splitting (80/20) and feature scaling using StandardScaler.
6. **Model Building**: Training and evaluating multiple regression models:
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
7. **Model Evaluation**: Assessment using MAE, RMSE, and R-squared metrics.
8. **Hyperparameter Tuning**: Optimization of the best performing model using RandomizedSearchCV.
9. **Feature Importance**: Analysis of relative feature contributions to model predictions.
10. **Serialization**: Exporting the final trained model and scaler utilizing joblib.

## Technologies Used
* `pandas`, `numpy` (Data Processing)
* `matplotlib`, `seaborn` (Data Visualization)
* `scikit-learn` (Machine Learning)

## Usage
1. Clone the repository.
2. Execute `House_Price_Prediction.ipynb` in a Jupyter Notebook or Google Colab environment.
3. The dataset is retrieved directly via `sklearn.datasets`.

## Results
The optimized Random Forest Regressor achieved an R-squared score of approximately 0.80 on the testing set. The serialized model (`house_price_model.pkl`) and scaler (`house_price_scaler.pkl`) are prepared for downstream inference.
