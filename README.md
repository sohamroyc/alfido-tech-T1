# Task 1: Data Preprocessing

## Overview
This project demonstrates a comprehensive data preprocessing pipeline for AI modeling using pandas and scikit-learn. The implementation includes data cleaning, normalization, and preparation for machine learning models.

## Features

### 🔍 **Exploratory Data Analysis**
- Dataset shape and column information
- Data types analysis
- Missing values detection and percentage calculation
- Descriptive statistics for numerical variables
- Categorical data summary and value counts

### 🧹 **Data Cleaning**
- **Missing Value Handling**: Imputation using mean for numerical and mode for categorical variables
- **Data Inconsistency Resolution**: Standardization of categorical values (education levels, city names)
- **Outlier Detection & Treatment**: IQR method to identify and cap outliers

### 📊 **Data Normalization**
- **Standard Scaling**: Z-score normalization for numerical variables
- **Label Encoding**: Converting categorical variables to numerical format
- **Feature Engineering**: Proper separation of numerical and categorical columns

### 🎯 **Model Preparation**
- Train-test split (80-20 ratio)
- Feature matrix and target variable separation
- Ready-to-use datasets for machine learning

### 📈 **Visualization**
- Distribution plots (before and after cleaning)
- Correlation matrix heatmap
- Automated chart generation and saving

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

## Usage

### Running the Complete Pipeline
```bash
python data_preprocessing.py
```

### Step-by-Step Process

1. **Load Sample Data**: Creates a realistic dataset with common data quality issues
2. **Explore Data**: Comprehensive analysis of data characteristics
3. **Clean Data**: Handle missing values, outliers, and inconsistencies
4. **Normalize Data**: Apply scaling and encoding techniques
5. **Prepare for Modeling**: Split data into training and test sets
6. **Visualize Results**: Generate charts and save them as PNG files

## Sample Output

The script will generate detailed output showing:

```
TASK 1: DATA PREPROCESSING
============================================================
Clean, normalize, and prepare a dataset for AI modeling using pandas and sklearn
============================================================

Step 1: Loading sample data...
   - Loaded dataset with 1000 rows and 6 columns

==================================================
EXPLORATORY DATA ANALYSIS
==================================================

Dataset Shape: (1000, 6)
Columns: ['age', 'income', 'education', 'city', 'satisfaction_score', 'purchase_amount']

==============================
DATA TYPES
==============================
age                    float64
income                 float64
education               object
city                    object
satisfaction_score     float64
purchase_amount        float64
dtype: object

==============================
MISSING VALUES
==============================
                Missing Count  Missing Percentage
age                       50                5.0
income                    30                3.0
education                 20                2.0

==============================
DESCRIPTIVE STATISTICS
==============================
              age        income  satisfaction_score  purchase_amount
count  950.000000  970.000000        1000.000000     1000.000000
mean    35.123456  50123.456789          5.456789     1000.123456
std     15.234567  20000.123456          2.345678      500.234567
min      5.123456  10000.000000          1.000000      100.000000
25%     25.000000  35000.000000          4.000000      600.000000
50%     35.000000  50000.000000          5.500000      900.000000
75%     45.000000  65000.000000          7.000000     1300.000000
max    120.000000 500000.000000         10.000000     5000.000000

==================================================
DATA CLEANING PROCESS
==================================================

1. Handling Missing Values...
   - age: Filled 0 missing values with mean (35.12)
   - income: Filled 0 missing values with mean (50123.46)
   - education: Filled 0 missing values with mode (Bachelor)

2. Handling Data Inconsistencies...
   - education: Standardized education levels
   - city: Standardized city names

3. Handling Outliers...
   - age: Capped 15 outliers using IQR method
   - income: Capped 25 outliers using IQR method
   - satisfaction_score: Capped 0 outliers using IQR method
   - purchase_amount: Capped 12 outliers using IQR method

==================================================
DATA NORMALIZATION
==================================================

Numerical columns: ['age', 'income', 'satisfaction_score', 'purchase_amount']
Categorical columns: ['education', 'city']

1. Applying Standard Scaling (Z-score normalization)...
   - Applied StandardScaler to numerical columns

2. Applying Label Encoding to categorical variables...
   - education: Encoded 4 unique values
   - city: Encoded 5 unique values

==================================================
PREPARING FOR MODELING
==================================================

Target variable: satisfaction_score
Feature matrix shape: (1000, 5)
Target variable shape: (1000,)

Train set: 800 samples
Test set: 200 samples

==================================================
CREATING DATA VISUALIZATIONS
==================================================

   - Saved visualization to 'data_preprocessing_visualization.png'
   - Saved correlation matrix to 'correlation_matrix.png'

============================================================
DATA PREPROCESSING COMPLETE!
============================================================

Summary:
- Original data shape: (1000, 6)
- Cleaned data shape: (1000, 6)
- Normalized data shape: (1000, 6)
- Training set: (800, 5)
- Test set: (200, 5)

The dataset is now ready for machine learning modeling!
```

## Generated Files

- `data_preprocessing_visualization.png`: Distribution plots showing data before and after cleaning
- `correlation_matrix.png`: Heatmap showing correlations between variables

## Key Learning Outcomes

1. **Data Quality Assessment**: Understanding common data issues and how to detect them
2. **Cleaning Techniques**: Proper handling of missing values, outliers, and inconsistencies
3. **Normalization Methods**: When and how to apply different scaling techniques
4. **Feature Engineering**: Preparing categorical and numerical data for ML models
5. **Visualization**: Creating meaningful charts to understand data transformations

## Next Steps

This preprocessed data is now ready for:
- **Task 2**: Machine Learning Model (Decision Tree/Logistic Regression)
- **Task 3**: Natural Language Processing
- **Task 4**: Image Classification

The cleaned and normalized dataset provides an excellent foundation for building predictive models! 