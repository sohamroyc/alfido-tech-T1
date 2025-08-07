import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    A comprehensive data preprocessing class for AI modeling
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='mean')
        self.categorical_columns = []
        self.numerical_columns = []
        
    def load_sample_data(self):
        """
        Create a sample dataset for demonstration
        """
        np.random.seed(42)
        n_samples = 1000
        
        # Generate sample data with various data quality issues
        data = {
            'age': np.random.normal(35, 15, n_samples),
            'income': np.random.normal(50000, 20000, n_samples),
            'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
            'city': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'], n_samples),
            'satisfaction_score': np.random.uniform(1, 10, n_samples),
            'purchase_amount': np.random.exponential(1000, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Introduce some data quality issues
        # Missing values
        df.loc[np.random.choice(df.index, 50), 'age'] = np.nan
        df.loc[np.random.choice(df.index, 30), 'income'] = np.nan
        df.loc[np.random.choice(df.index, 20), 'education'] = np.nan
        
        # Outliers
        df.loc[np.random.choice(df.index, 10), 'income'] = np.random.uniform(200000, 500000, 10)
        df.loc[np.random.choice(df.index, 5), 'age'] = np.random.uniform(100, 120, 5)
        
        # Inconsistent data
        df.loc[np.random.choice(df.index, 15), 'education'] = 'bachelor'
        df.loc[np.random.choice(df.index, 10), 'city'] = 'NYC'
        
        return df
    
    def explore_data(self, df):
        """
        Perform exploratory data analysis
        """
        print("=" * 50)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 50)
        
        print(f"\nDataset Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        print("\n" + "=" * 30)
        print("DATA TYPES")
        print("=" * 30)
        print(df.dtypes)
        
        print("\n" + "=" * 30)
        print("MISSING VALUES")
        print("=" * 30)
        missing_data = df.isnull().sum()
        missing_percent = (missing_data / len(df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Missing Percentage': missing_percent
        })
        print(missing_df[missing_df['Missing Count'] > 0])
        
        print("\n" + "=" * 30)
        print("DESCRIPTIVE STATISTICS")
        print("=" * 30)
        print(df.describe())
        
        print("\n" + "=" * 30)
        print("CATEGORICAL DATA SUMMARY")
        print("=" * 30)
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            print(f"\n{col}:")
            print(df[col].value_counts())
            print(f"Unique values: {df[col].nunique()}")
    
    def clean_data(self, df):
        """
        Clean the dataset by handling missing values, outliers, and inconsistencies
        """
        print("\n" + "=" * 50)
        print("DATA CLEANING PROCESS")
        print("=" * 50)
        
        df_cleaned = df.copy()
        
        # 1. Handle missing values
        print("\n1. Handling Missing Values...")
        for col in df_cleaned.columns:
            if df_cleaned[col].isnull().sum() > 0:
                if df_cleaned[col].dtype in ['int64', 'float64']:
                    # For numerical columns, use mean imputation
                    mean_val = df_cleaned[col].mean()
                    df_cleaned[col].fillna(mean_val, inplace=True)
                    print(f"   - {col}: Filled {df_cleaned[col].isnull().sum()} missing values with mean ({mean_val:.2f})")
                else:
                    # For categorical columns, use mode imputation
                    mode_val = df_cleaned[col].mode()[0]
                    df_cleaned[col].fillna(mode_val, inplace=True)
                    print(f"   - {col}: Filled {df_cleaned[col].isnull().sum()} missing values with mode ({mode_val})")
        
        # 2. Handle inconsistencies in categorical data
        print("\n2. Handling Data Inconsistencies...")
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            # Standardize education levels
            if col == 'education':
                df_cleaned[col] = df_cleaned[col].str.lower()
                df_cleaned[col] = df_cleaned[col].replace({
                    'bachelor': 'Bachelor',
                    'master': 'Master',
                    'phd': 'PhD',
                    'high school': 'High School'
                })
                print(f"   - {col}: Standardized education levels")
            
            # Standardize city names
            if col == 'city':
                df_cleaned[col] = df_cleaned[col].replace({
                    'NYC': 'New York'
                })
                print(f"   - {col}: Standardized city names")
        
        # 3. Handle outliers using IQR method
        print("\n3. Handling Outliers...")
        numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            Q1 = df_cleaned[col].quantile(0.25)
            Q3 = df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers_count = ((df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)).sum()
            if outliers_count > 0:
                # Cap outliers instead of removing them
                df_cleaned[col] = np.where(df_cleaned[col] < lower_bound, lower_bound, df_cleaned[col])
                df_cleaned[col] = np.where(df_cleaned[col] > upper_bound, upper_bound, df_cleaned[col])
                print(f"   - {col}: Capped {outliers_count} outliers using IQR method")
        
        return df_cleaned
    
    def normalize_data(self, df):
        """
        Normalize numerical data using different scaling methods
        """
        print("\n" + "=" * 50)
        print("DATA NORMALIZATION")
        print("=" * 50)
        
        df_normalized = df.copy()
        
        # Identify numerical and categorical columns
        self.numerical_columns = df_normalized.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = df_normalized.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nNumerical columns: {self.numerical_columns}")
        print(f"Categorical columns: {self.categorical_columns}")
        
        # 1. Standard Scaling (Z-score normalization)
        print("\n1. Applying Standard Scaling (Z-score normalization)...")
        scaler = StandardScaler()
        df_normalized[self.numerical_columns] = scaler.fit_transform(df_normalized[self.numerical_columns])
        print("   - Applied StandardScaler to numerical columns")
        
        # 2. Label Encoding for categorical variables
        print("\n2. Applying Label Encoding to categorical variables...")
        for col in self.categorical_columns:
            le = LabelEncoder()
            df_normalized[col] = le.fit_transform(df_normalized[col])
            print(f"   - {col}: Encoded {len(le.classes_)} unique values")
        
        return df_normalized
    
    def prepare_for_modeling(self, df, target_column='satisfaction_score'):
        """
        Prepare the final dataset for machine learning modeling
        """
        print("\n" + "=" * 50)
        print("PREPARING FOR MODELING")
        print("=" * 50)
        
        # Remove target column from features
        if target_column in df.columns:
            X = df.drop(target_column, axis=1)
            y = df[target_column]
            print(f"Target variable: {target_column}")
        else:
            X = df
            y = None
            print("No target variable specified")
        
        print(f"Feature matrix shape: {X.shape}")
        if y is not None:
            print(f"Target variable shape: {y.shape}")
        
        # Split the data
        if y is not None:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            print(f"\nTrain set: {X_train.shape[0]} samples")
            print(f"Test set: {X_test.shape[0]} samples")
            
            return X_train, X_test, y_train, y_test
        else:
            return X
    
    def visualize_data(self, df_original, df_cleaned, df_normalized):
        """
        Create visualizations to understand the data
        """
        print("\n" + "=" * 50)
        print("CREATING DATA VISUALIZATIONS")
        print("=" * 50)
        
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Data Preprocessing Visualization', fontsize=16, fontweight='bold')
        
        # 1. Distribution of numerical variables (before cleaning)
        numerical_cols = df_original.select_dtypes(include=[np.number]).columns[:3]
        for i, col in enumerate(numerical_cols):
            axes[0, i].hist(df_original[col].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, i].set_title(f'{col} Distribution (Original)')
            axes[0, i].set_xlabel(col)
            axes[0, i].set_ylabel('Frequency')
        
        # 2. Distribution after cleaning
        for i, col in enumerate(numerical_cols):
            axes[1, i].hist(df_cleaned[col], bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
            axes[1, i].set_title(f'{col} Distribution (Cleaned)')
            axes[1, i].set_xlabel(col)
            axes[1, i].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('data_preprocessing_visualization.png', dpi=300, bbox_inches='tight')
        print("   - Saved visualization to 'data_preprocessing_visualization.png'")
        
        # Correlation matrix (only numerical columns)
        plt.figure(figsize=(10, 8))
        numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        correlation_matrix = df_cleaned[numerical_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix (Cleaned Data - Numerical Only)')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        print("   - Saved correlation matrix to 'correlation_matrix.png'")
        
        plt.show()

def main():
    """
    Main function to demonstrate the complete data preprocessing pipeline
    """
    print("TASK 1: DATA PREPROCESSING")
    print("=" * 60)
    print("Clean, normalize, and prepare a dataset for AI modeling using pandas and sklearn")
    print("=" * 60)
    
    # Initialize the preprocessor
    preprocessor = DataPreprocessor()
    
    # 1. Load sample data
    print("\nStep 1: Loading sample data...")
    df_original = preprocessor.load_sample_data()
    print(f"   - Loaded dataset with {df_original.shape[0]} rows and {df_original.shape[1]} columns")
    
    # 2. Explore the data
    preprocessor.explore_data(df_original)
    
    # 3. Clean the data
    df_cleaned = preprocessor.clean_data(df_original)
    
    # 4. Normalize the data
    df_normalized = preprocessor.normalize_data(df_cleaned)
    
    # 5. Prepare for modeling
    X_train, X_test, y_train, y_test = preprocessor.prepare_for_modeling(df_normalized)
    
    # 6. Create visualizations
    preprocessor.visualize_data(df_original, df_cleaned, df_normalized)
    
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING COMPLETE!")
    print("=" * 60)
    print("\nSummary:")
    print(f"- Original data shape: {df_original.shape}")
    print(f"- Cleaned data shape: {df_cleaned.shape}")
    print(f"- Normalized data shape: {df_normalized.shape}")
    print(f"- Training set: {X_train.shape}")
    print(f"- Test set: {X_test.shape}")
    print("\nThe dataset is now ready for machine learning modeling!")

if __name__ == "__main__":
    main() 