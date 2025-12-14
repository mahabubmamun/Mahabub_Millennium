"""
Exploratory Data Analysis (EDA) module for automobile dataset.
Handles analysis, visualization, and outlier detection.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Tuple, Dict, List


class AutomobileEDA:
    """Class to perform exploratory data analysis on automobile dataset."""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize EDA with dataset.
        
        Args:
            data: Automobile dataset
        """
        self.data = data.copy()
        self.numeric_cols = None
        self.categorical_cols = None
        
    def identify_column_types(self) -> Tuple[List[str], List[str]]:
        """
        Identify numeric and categorical columns.
        
        Returns:
            Tuple of (numeric_columns, categorical_columns)
        """
        self.numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = self.data.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nNumeric features: {len(self.numeric_cols)}")
        print(f"Categorical features: {len(self.categorical_cols)}")
        
        return self.numeric_cols, self.categorical_cols
    
    def analyze_missing_values(self, visualize: bool = True) -> pd.DataFrame:
        """
        Analyze and visualize missing values.
        
        Args:
            visualize: Whether to create visualization
            
        Returns:
            DataFrame with missing value statistics
        """
        missing = self.data.isnull().sum()
        missing_pct = (missing / len(self.data)) * 100
        missing_df = pd.DataFrame({
            'Missing_Count': missing,
            'Percentage': missing_pct
        })
        missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values(
            'Missing_Count', ascending=False
        )
        
        if len(missing_df) > 0:
            print("\nFeatures with missing values:")
            print(missing_df)
            
            if visualize:
                plt.figure(figsize=(12, 6))
                missing_df['Percentage'].plot(kind='barh', color='coral')
                plt.xlabel('Percentage Missing')
                plt.title('Missing Values by Feature')
                plt.tight_layout()
                plt.show()
        else:
            print("\nNo missing values found!")
        
        return missing_df
    
    def clean_price_data(self) -> pd.DataFrame:
        """
        Remove rows with missing price values.
        
        Returns:
            Cleaned dataset
        """
        initial_len = len(self.data)
        self.data = self.data.dropna(subset=['price'])
        removed = initial_len - len(self.data)
        
        if removed > 0:
            print(f"\nRemoved {removed} rows with missing price values")
        
        return self.data
    
    def analyze_target_distribution(self, target_col: str = 'price') -> None:
        """
        Analyze and visualize target variable distribution.
        
        Args:
            target_col: Name of target column
        """
        if target_col not in self.data.columns:
            print(f"Column '{target_col}' not found in dataset")
            return
        
        # Statistics
        print(f"\n{target_col.title()} Statistics:")
        print(f"Mean: ${self.data[target_col].mean():.2f}")
        print(f"Median: ${self.data[target_col].median():.2f}")
        print(f"Std Dev: ${self.data[target_col].std():.2f}")
        print(f"Skewness: {self.data[target_col].skew():.2f}")
        print(f"Kurtosis: {self.data[target_col].kurtosis():.2f}")
        
        # Visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Histogram
        axes[0, 0].hist(self.data[target_col], bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel(target_col.title())
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title(f'{target_col.title()} Distribution')
        
        # Box plot
        axes[0, 1].boxplot(self.data[target_col])
        axes[0, 1].set_ylabel(target_col.title())
        axes[0, 1].set_title(f'{target_col.title()} Box Plot')
        
        # Q-Q plot
        stats.probplot(self.data[target_col], dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title(f'{target_col.title()} Q-Q Plot')
        
        # Log-transformed
        axes[1, 1].hist(np.log1p(self.data[target_col]), bins=30, 
                       edgecolor='black', alpha=0.7, color='green')
        axes[1, 1].set_xlabel(f'Log({target_col.title()})')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title(f'Log-Transformed {target_col.title()} Distribution')
        
        plt.tight_layout()
        plt.show()
    
    def plot_categorical_vs_target(self, target_col: str = 'price', 
                                   max_unique: int = 10) -> None:
        """
        Plot categorical features against target variable.
        
        Args:
            target_col: Name of target column
            max_unique: Maximum unique values for categorical feature
        """
        if self.categorical_cols is None:
            self.identify_column_types()
        
        categorical_features = [
            col for col in self.categorical_cols 
            if self.data[col].nunique() < max_unique
        ]
        
        n_features = min(6, len(categorical_features))
        if n_features == 0:
            print("No suitable categorical features found")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, feature in enumerate(categorical_features[:n_features]):
            self.data.boxplot(column=target_col, by=feature, ax=axes[idx])
            axes[idx].set_title(f'{target_col.title()} by {feature}')
            axes[idx].set_xlabel(feature)
            axes[idx].set_ylabel(target_col.title())
            plt.sca(axes[idx])
            plt.xticks(rotation=45, ha='right')
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(f'{target_col.title()} Distribution by Categorical Features', y=1.02)
        plt.tight_layout()
        plt.show()
    
    def analyze_correlations(self, target_col: str = 'price', 
                            threshold: float = 0.5) -> pd.Series:
        """
        Analyze and visualize feature correlations.
        
        Args:
            target_col: Name of target column
            threshold: Minimum threshold to keep columns
            
        Returns:
            Correlation series with target
        """
        if self.numeric_cols is None:
            self.identify_column_types()
        
        # Select numeric columns and remove those with too many NaN
        numeric_data = self.data[self.numeric_cols].dropna(
            axis=1, thresh=len(self.data) * 0.5
        )
        
        # Calculate correlation matrix
        correlation_matrix = numeric_data.corr()
        
        # Plot full correlation matrix
        plt.figure(figsize=(16, 14))
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix', fontsize=16, pad=20)
        plt.tight_layout()
        plt.show()
        
        # Correlation with target
        if target_col in correlation_matrix.columns:
            price_corr = correlation_matrix[target_col].sort_values(ascending=False)
            
            print(f"\nTop 10 Features Correlated with {target_col.title()}:")
            print(price_corr.head(10))
            
            # Visualize top correlations
            plt.figure(figsize=(10, 8))
            price_corr.head(15).plot(kind='barh', color='steelblue')
            plt.xlabel(f'Correlation with {target_col.title()}')
            plt.title(f'Top 15 Features Correlated with {target_col.title()}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.show()
            
            return price_corr
        else:
            print(f"Target column '{target_col}' not found in correlation matrix")
            return pd.Series()
    
    def plot_top_correlations_scatter(self, price_corr: pd.Series, 
                                     target_col: str = 'price', 
                                     n_features: int = 9) -> None:
        """
        Create scatter plots for top correlated features.
        
        Args:
            price_corr: Correlation series with target
            target_col: Name of target column
            n_features: Number of features to plot
        """
        print(f"\n--- SCATTER PLOTS: TOP CORRELATED FEATURES ---")
        
        top_features = price_corr.head(n_features + 1).index.tolist()
        if target_col in top_features:
            top_features.remove(target_col)
        
        n_plots = min(n_features, len(top_features))
        rows = int(np.ceil(n_plots / 3))
        
        fig, axes = plt.subplots(rows, 3, figsize=(15, 5 * rows))
        axes = axes.flatten() if rows > 1 else [axes] if n_plots == 1 else axes
        
        for idx, feature in enumerate(top_features[:n_plots]):
            axes[idx].scatter(self.data[feature], self.data[target_col], alpha=0.5)
            axes[idx].set_xlabel(feature)
            axes[idx].set_ylabel(target_col.title())
            axes[idx].set_title(f'{feature} vs {target_col.title()}\nCorr: {price_corr[feature]:.3f}')
        
        # Hide unused subplots
        for idx in range(n_plots, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def detect_outliers(self, method: str = 'iqr') -> pd.DataFrame:
        """
        Detect outliers in numeric columns.
        
        Args:
            method: Method to use ('iqr' or 'zscore')
            
        Returns:
            DataFrame with outlier statistics
        """
        if self.numeric_cols is None:
            self.identify_column_types()
        
        outliers_summary = {}
        
        for col in self.numeric_cols:
            if col in self.data.columns:
                data_col = self.data[col].dropna()
                
                if len(data_col) > 0:
                    if method == 'iqr':
                        Q1 = data_col.quantile(0.25)
                        Q3 = data_col.quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        outliers = data_col[(data_col < lower_bound) | (data_col > upper_bound)]
                    elif method == 'zscore':
                        z_scores = np.abs(stats.zscore(data_col))
                        outliers = data_col[z_scores > 3]
                    else:
                        raise ValueError("Method must be 'iqr' or 'zscore'")
                    
                    if len(outliers) > 0:
                        outliers_summary[col] = {
                            'count': len(outliers),
                            'percentage': (len(outliers) / len(data_col)) * 100
                        }
        
        outliers_df = pd.DataFrame(outliers_summary).T
        
        if len(outliers_df) > 0:
            outliers_df = outliers_df.sort_values('percentage', ascending=False)
            print(f"\nOutliers detected ({method.upper()} method):")
            print(outliers_df)
        else:
            print("\nNo outliers detected!")
        
        return outliers_df
    
    def run_full_eda(self, target_col: str = 'price') -> Dict:
        """
        Run complete EDA pipeline.
        
        Args:
            target_col: Name of target column
            
        Returns:
            Dictionary containing analysis results
        """
        print("=" * 60)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        results = {}
        
        # Identify column types
        results['numeric_cols'], results['categorical_cols'] = self.identify_column_types()
        
        # Analyze missing values
        results['missing_values'] = self.analyze_missing_values()
        
        # Clean price data
        self.clean_price_data()
        
        # Analyze target distribution
        self.analyze_target_distribution(target_col)
        
        # Categorical vs target
        self.plot_categorical_vs_target(target_col)
        
        # Correlations
        price_corr = self.analyze_correlations(target_col)
        results['correlations'] = price_corr
        
        # Scatter plots
        if len(price_corr) > 0:
            self.plot_top_correlations_scatter(price_corr, target_col)
        
        # Outlier detection
        results['outliers'] = self.detect_outliers()
        
        print("\n" + "=" * 60)
        print("EDA COMPLETED")
        print("=" * 60)
        
        return results