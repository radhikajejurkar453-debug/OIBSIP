# House Price Prediction

## Project Overview

This project focuses on predicting house prices using Machine Learning techniques. It was completed as part of the **Oasis Infobyte Data Analytics Internship – Level 2, Task 1**.

The project involves data cleaning, exploratory data analysis (EDA), feature selection, data preprocessing, model training, and evaluation using different regression algorithms.

## Objectives

- Understand and explore the house price dataset.
- Perform data cleaning and preprocessing.
- Analyze relationships between features and house prices.
- Build and compare different regression models.
- Evaluate model performance using regression metrics.
- Visualize actual and predicted prices and model errors.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Dataset Information

The dataset contains **2,000 records and 10 original columns**.

The features used in the project include:

| Feature | Description |
|---|---|
| Area | Area of the house |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Floors | Number of floors |
| YearBuilt | Year the house was built |
| Location | Location of the house |
| Condition | Condition of the house |
| Garage | Garage availability |
| Price | Target variable |

The `Id` column was removed because it does not provide meaningful information for price prediction.

After removing the ID column, the dataset contained **2,000 rows and 9 columns**.

## 1. Data Cleaning and Preprocessing

The following steps were performed:

- Checked the dataset structure and data types.
- Checked for missing values.
- Checked and removed duplicate records, if present.
- Removed the unnecessary `Id` column.
- Separated numerical and categorical features.
- Applied median imputation to numerical features.
- Applied most-frequent imputation to categorical features.
- Used `StandardScaler` for numerical features.
- Applied `OneHotEncoder` to categorical features.

The dataset contained no missing values or duplicate records.

## 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the distribution of house prices and relationships between different features.

The following analyses were performed:

- Descriptive statistical analysis.
- House price distribution.
- Correlation analysis.
- Correlation heatmap.
- Analysis of numerical and categorical features.

### Descriptive Statistics

| Statistic | House Price |
|---|---:|
| Mean | 537,676.86 |
| Standard Deviation | 276,428.85 |
| Minimum | 50,005 |
| Median | 539,254 |
| Maximum | 999,656 |

## 3. Feature Selection and Correlation Analysis

The correlation between numerical features and the target variable (`Price`) was examined.

The observed correlations with Price were:

| Feature | Correlation |
|---|---:|
| Floors | 0.05589 |
| Bathrooms | -0.01574 |
| YearBuilt | 0.00485 |
| Bedrooms | -0.00347 |
| Area | 0.00154 |

The numerical features showed very weak linear correlations with house prices.

## 4. Model Building

Three regression algorithms were implemented and evaluated:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression

The dataset was divided into training and testing sets using an 80:20 split.

- **Training records:** 1,600
- **Testing records:** 400
- **Random state:** 42

## 5. Model Evaluation

The models were evaluated using the following metrics:

- **Mean Squared Error (MSE):** Measures the average squared difference between actual and predicted values.
- **Root Mean Squared Error (RMSE):** Represents prediction error in the same unit as the target variable.
- **Mean Absolute Error (MAE):** Measures the average absolute prediction error.
- **R² Score:** Measures how well the model explains variations in the target variable.

### Model Comparison

| Model | MSE | RMSE | MAE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 78,321,466,146.03 | 279,859.73 | 243,241.98 | -0.00672 |
| Ridge Regression | 78,321,118,364.31 | 279,859.10 | 243,243.24 | -0.00671 |
| Lasso Regression | 78,321,449,243.69 | 279,859.70 | 243,241.97 | -0.00672 |

**Best result:** Ridge Regression achieved the lowest RMSE and the highest R² score among the three models. However, the difference between the models was extremely small.

The negative R² scores indicate that the models did not perform well on the test data and performed slightly worse than a baseline that predicts the average house price.

## 6. Visualizations

The following visualizations were generated during the project and saved in the `output` folder.

### 1. Actual vs. Predicted House Prices

![Actual vs Predicted](output/actual_vs_predicted.png)

This scatter plot compares actual house prices with the prices predicted by the Ridge Regression model.

- The diagonal line represents perfect predictions.
- The predicted values are concentrated around the middle price range.
- The points are widely spread from the diagonal line, indicating large prediction errors.

### 2. Correlation Heatmap

![Correlation Heatmap](output/correlation_heatmap.png)

The correlation heatmap displays the relationships between numerical features.

- The diagonal values are 1 because each feature is perfectly correlated with itself.
- Most relationships between different features are close to zero.
- Price has very weak linear correlations with the numerical features.

### 3. Feature Coefficients

![Feature Coefficients](output/feature_coefficients.png)

This horizontal bar chart displays the coefficients of the features used by the Ridge Regression model.

- Positive coefficients indicate a positive relationship with the predicted price, keeping other features constant.
- Negative coefficients indicate a negative relationship.
- The coefficient values help show how the encoded features influence the model's predictions.

These coefficients represent the model's learned relationships and should not be interpreted as proof of real-world causation.

### 4. House Price Distribution

![Price Distribution](output/price_distribution.png)

This histogram shows the distribution of house prices in the dataset.

- House prices are spread across a wide range.
- The distribution appears relatively uniform.
- The chart helps understand the frequency of different house price ranges.

### 5. Residual Plot

![Residual Plot](output/residual_plot.png)

The residual plot shows the difference between actual and predicted prices against predicted prices.

- Residuals are spread around the zero reference line.
- The errors are relatively large.
- The wide spread indicates that the model is not accurately predicting house prices.

## 7. Project Findings

- The dataset contained 2,000 records.
- No missing values or duplicate records were found.
- Numerical features showed weak linear correlations with the target variable.
- Ridge Regression achieved the lowest RMSE among the three models, but only by a very small margin.
- All three models produced negative R² scores.
- The actual-versus-predicted and residual plots indicate that the models have limited predictive performance.

## 8. Conclusion

This project provided practical experience in data cleaning, exploratory data analysis, feature preprocessing, regression model building, and model evaluation.

Linear Regression, Ridge Regression, and Lasso Regression were implemented and compared.

Although Ridge Regression achieved the best result among the tested models, all three models showed poor predictive performance. This highlights the importance of understanding the dataset, selecting meaningful features, and evaluating machine learning models using appropriate metrics and visualizations.

## 9. Project Structure

```text
DataAnalytics-L2-Task1-HousePricePrediction/
│
├── dataset/
│   └── house_price.csv
│
├── output/
│   ├── actual_vs_predicted.png
│   ├── correlation_heatmap.png
│   ├── feature_coefficients.png
│   ├── price_distribution.png
│   ├── residual_plot.png
│   ├── descriptive_statistics.csv
│   ├── missing_values_report.csv
│   ├── correlation_matrix.csv
│   ├── model_comparison.csv
│   ├── feature_coefficients.csv
│   ├── house_price_predictions.csv
│   └── project_summary.txt
│
├── House_Price_Prediction.ipynb
└── README.md
```

## 10. How to Run the Project

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_LINK
```

2. Navigate to the project folder:

```bash
cd DataAnalytics-L2-Task1-HousePricePrediction
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

4. Open Jupyter Notebook:

```bash
jupyter notebook
```

5. Open and run `House_Price_Prediction.ipynb`.

## Internship Details

- **Organization:** Oasis Infobyte
- **Internship Track:** Data Analytics
- **Level:** Level 2
- **Task:** Task 1 – House Price Prediction

---

**Project Status:** Completed

**Author:** Radhika Jejurkar