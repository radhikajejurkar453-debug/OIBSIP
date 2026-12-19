# Retail Sales Data Analysis – Exploratory Data Analysis (EDA)

## Project Overview

This project was developed as part of the **Oasis Infobyte Data Analytics Internship – Level 1, Task 1: EDA on Retail Sales Data**.

The main objective is to perform Exploratory Data Analysis (EDA) on a retail sales dataset to understand sales performance, customer demographics, product category performance and purchasing trends.

Python libraries such as Pandas, Matplotlib and Seaborn are used to clean, analyse and visualise the dataset.

The analysis helps identify useful business insights and provides recommendations to improve retail sales and customer engagement.

## Project Objectives

- Load and inspect the retail sales dataset.
- Understand the structure, data types and dimensions of the dataset.
- Identify missing values and duplicate records.
- Perform descriptive statistical analysis.
- Analyse monthly and quarterly sales trends.
- Study customer demographics, including age and gender.
- Analyse sales and quantity by product category.
- Identify top-performing customers.
- Examine correlations between numerical variables.
- Create meaningful visualisations.
- Develop actionable business recommendations.

## Technologies and Tools Used

| Tool / Library | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Jupyter Notebook / PyCharm | Development environment |

## Dataset Information

The project uses a retail sales dataset containing **1,000 transactions and 9 columns**.

### Dataset Columns

| Column | Description |
|---|---|
| Transaction ID | Unique transaction identifier |
| Date | Transaction date |
| Customer ID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Product Category | Purchased product category |
| Quantity | Number of items purchased |
| Price per Unit | Price of one product unit |
| Total Amount | Total transaction amount |

### Dataset Overview

- **Total Records:** 1,000
- **Total Columns:** 9
- **Numerical Columns:** 5
- **Categorical Columns:** 4

## Project Workflow

### 1. Data Loading and Initial Inspection

The dataset was loaded using Pandas.

Initial inspection included:

- Displaying the first five records.
- Checking dataset dimensions.
- Identifying column names.
- Checking data types.
- Examining missing values.
- Generating descriptive statistics.

### 2. Data Cleaning

The dataset was checked for missing values and duplicate records.

**Data Cleaning Results:**

| Data Quality Check | Result |
|---|---:|
| Missing Values | 0 |
| Duplicate Records | 0 |
| Records Retained After Cleaning | 1,000 |

The date column was converted into an appropriate datetime format for time-series analysis.

### 3. Descriptive Statistical Analysis

Descriptive statistics were used to understand the numerical characteristics of the dataset.

| Metric | Age | Quantity | Price per Unit | Total Amount |
|---|---:|---:|---:|---:|
| Mean | 41.39 | 2.51 | 179.89 | 456.00 |
| Median | 42 | 3 | 50 | 135 |
| Standard Deviation | 13.68 | 1.13 | 189.68 | 560.00 |
| Minimum | 18 | 1 | 25 | 25 |
| Maximum | 64 | 4 | 500 | 2,000 |

The average transaction amount is 456, while the median transaction amount is 135.

This difference suggests that some high-value transactions increase the average sales amount.

### 4. Sales Performance Analysis

The following business metrics were calculated:

| Metric | Result |
|---|---:|
| Total Transactions | 1,000 |
| Total Sales | 456,000 |
| Average Transaction Amount | 456 |
| Total Quantity Sold | 2,514 |
| Total Customers | 1,000 |
| Average Customer Age | 41.39 |

### 5. Product Category Analysis

Sales revenue and quantity sold were analysed across the three product categories.

**Revenue by Product Category**

| Product Category | Total Revenue |
|---|---:|
| Electronics | 156,905 |
| Clothing | 155,580 |
| Beauty | 143,515 |

**Quantity Sold by Product Category**

| Product Category | Quantity Sold |
|---|---:|
| Clothing | 894 |
| Electronics | 849 |
| Beauty | 771 |

**Observation:**

Electronics generated the highest revenue, while Clothing recorded the highest quantity sold.

This indicates that Electronics generated more revenue despite selling fewer units than Clothing.

### 6. Customer Gender Analysis

Sales were analysed according to customer gender.

| Gender | Transactions | Total Sales |
|---|---:|---:|
| Female | 510 | 232,840 |
| Male | 490 | 223,160 |

**Observation:**

Female customers accounted for 51% of transactions and generated higher total sales than male customers.

### 7. Customer Age Group Analysis

Customers were divided into different age groups to understand purchasing behaviour.

| Age Group | Total Sales |
|---|---:|
| Below 20 | 34,730 |
| 20–30 | 98,215 |
| 31–40 | 95,950 |
| 41–50 | 93,795 |
| 51–60 | 100,085 |
| Above 60 | 33,225 |

**Observation:**

Customers aged 51–60 generated the highest sales, followed by customers aged 20–30.

This suggests that middle-aged customers represent an important sales segment.

### 8. Monthly Sales Trend Analysis

Monthly sales were analysed to understand changes in retail performance over time.

| Month | Total Sales |
|---|---:|
| January 2023 | 35,450 |
| February 2023 | 44,060 |
| March 2023 | 28,990 |
| April 2023 | 33,870 |
| May 2023 | 53,150 |
| June 2023 | 36,715 |
| July 2023 | 35,465 |
| August 2023 | 36,960 |
| September 2023 | 23,620 |
| October 2023 | 46,580 |
| November 2023 | 34,920 |
| December 2023 | 44,690 |
| January 2024 | 1,530 |

**Observations:**

- May 2023 recorded the highest monthly sales of 53,150.
- September 2023 recorded the lowest monthly sales of 23,620.
- Sales increased significantly in October 2023.
- January 2024 contains only a small number of transactions compared with earlier months, so it should not be directly compared without checking the dataset's coverage.

### 9. Top Customers Analysis

The analysis identified the top five customers by total transaction amount.

| Customer ID | Total Sales |
|---|---:|
| CUST015 | 2,000 |
| CUST412 | 2,000 |
| CUST970 | 2,000 |
| CUST547 | 2,000 |
| CUST281 | 2,000 |

**Observation:**

The five listed customers each generated 2,000 in sales, indicating high-value transactions.

### 10. Correlation Analysis

A correlation matrix was generated to examine relationships between numerical variables.

| Variables | Correlation |
|---|---:|
| Age and Total Amount | -0.0606 |
| Quantity and Total Amount | 0.3737 |
| Price per Unit and Total Amount | 0.8519 |
| Quantity and Price per Unit | 0.0175 |

**Observations:**

- Price per Unit has a strong positive correlation with Total Amount.
- Quantity has a moderate positive correlation with Total Amount.
- Age has a very weak negative correlation with Total Amount.

This suggests that transaction value is more closely associated with product price and quantity than customer age.

## Key Business Insights

1. **Electronics generates the highest revenue:** Electronics generated 156,905, making it the leading product category by revenue.

2. **Clothing has the highest sales quantity:** Clothing recorded 894 units sold, indicating strong purchasing demand.

3. **Female customers generate higher revenue:** Female customers generated 232,840 compared with 223,160 from male customers.

4. **Customers aged 51–60 contribute the highest sales:** This age group generated 100,085 in total sales.

5. **May is the strongest sales month:** May 2023 recorded the highest monthly sales of 53,150.

6. **Product price strongly influences transaction value:** The correlation between Price per Unit and Total Amount is 0.8519.

## Business Recommendations

Based on the analysis, the following recommendations can be made:

### 1. Improve Electronics Marketing

Electronics generated the highest revenue. The business should promote popular electronics products through targeted advertising and seasonal offers.

### 2. Increase Clothing Revenue

Clothing recorded the highest quantity sold. Bundled offers, cross-selling and promotional campaigns could help increase its average transaction value.

### 3. Develop Targeted Customer Campaigns

Female customers generated higher sales in this dataset. The business can investigate product preferences and design relevant promotional campaigns while continuing to serve all customer groups.

### 4. Focus on High-Contributing Age Groups

Customers aged 51–60 generated the highest sales. Special promotions and relevant product recommendations may help maintain engagement with this customer group.

### 5. Analyse Seasonal Sales Patterns

May recorded the highest monthly sales. The business can examine what contributed to this performance and consider similar promotional campaigns in other months.

## Visualizations

The project includes the following visualisations:

1. Monthly Sales Trend.
2. Quarterly Sales Trend.
3. Customer Age Group Distribution.
4. Gender-wise Sales Analysis.
5. Revenue by Product Category.
6. Quantity Sold by Product Category.
7. Correlation Heatmap.
8. Top Customers Analysis.

## Project Limitations

- The dataset contains product categories but does not include individual product names. Therefore, a top 10 best-selling individual product analysis cannot be performed using the available columns.
- January 2024 has only limited transaction records compared with 2023.
- The dataset contains only 1,000 transactions, so findings should not automatically be generalised to all retail businesses.
- Correlation does not establish causation.

## Conclusion

This Exploratory Data Analysis project provides an overview of retail sales performance, customer demographics and purchasing trends.

The analysis identified Electronics as the highest-revenue category, Clothing as the highest-quantity category, and May 2023 as the strongest sales month.

It also highlighted differences in purchasing behaviour across gender and age groups.

The findings can help businesses improve product marketing, understand customer preferences, identify sales trends and develop more effective business strategies.

Through this project, practical experience was gained in Python programming, data cleaning, descriptive statistics, exploratory data analysis, time-series analysis and data visualisation.

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd DataAnalytics-L1-EDARetailSales
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn
```

### Step 4: Add the Dataset

Place the dataset file in the project directory.

**Dataset filename:**

```text
retail_sales_dataset.csv
```

### Step 5: Execute the Python Script

```bash
python retail_sales_eda.py
```

The analysis results and generated visualisations will be saved in the configured output directory.

## Internship Details

- **Organization:** Oasis Infobyte
- **Internship:** Data Analytics Internship
- **Track:** Data Analytics
- **Level:** Level 1
- **Task:** Task 1 – EDA on Retail Sales Data

## Author

**Radhika Jejurkar**