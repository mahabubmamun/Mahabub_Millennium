"""
Data preprocessing module for automobile dataset.
Handles data transformation, feature engineering, and preparation for modeling.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from typing import Tuple, List, Optional


class DataTypeConverter(BaseEstimator, TransformerMixin):
    """Convert data types appropriately."""
    
    def fit(self, X, y=None):
        """Fit method (does nothing, for sklearn compatibility)."""
        return self
    
    def transform(self, X):
        """
        Convert object columns to numeric where possible.
        
        Args:
            X: Input dataframe
            
        Returns:
            Transformed dataframe
        """
        X = X.copy()
        for col in X.columns:
            if X[col].dtype == 'object':
                try:
                    X[col] = pd.to_numeric(X[col], errors='ignore')
                except:
                    pass
        return X


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Handle outliers using IQR method."""
    
    def __init__(self, factor: float = 1.5):
        """
        Initialize outlier handler.
        
        Args:
            factor: IQR multiplication factor (default 1.5)
        """
        self.factor = factor
        self.bounds = {}
    
    def fit(self, X, y=None):
        """
        Calculate outlier bounds for each numeric column.
        
        Args:
            X: Input dataframe
            y: Target variable (not used)
            
        Returns:
            self
        """
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.select_dtypes(include=[np.number]).columns:
            Q1 = X_df[col].quantile(0.25)
            Q3 = X_df[col].quantile(0.75)
            IQR = Q3 - Q1
            self.bounds[col] = {
                'lower': Q1 - self.factor * IQR,
                'upper': Q3 + self.factor * IQR
            }
        return self

    def transform(self, X):
        """
        Clip outliers to bounds.
        
        Args:
            X: Input dataframe
            
        Returns:
            Dataframe with clipped outliers
        """
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col, bounds in self.bounds.items():
            if col in X_df.columns:
                X_df[col] = X_df[col].clip(lower=bounds['lower'], upper=bounds['upper'])
        return X_df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create engineered features from existing ones."""
    
    def __init__(self):
        """Initialize feature engineer."""
        self.feature_names = None
    
    def fit(self, X, y=None):
        """Fit method (does nothing, for sklearn compatibility)."""
        return self
    
    def transform(self, X):
        """
        Create engineered features.
        
        Args:
            X: Input dataframe
            
        Returns:
            Dataframe with additional engineered features
        """
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        
        # Power-to-weight ratio
        if 'horsepower' in X_df.columns and 'curb-weight' in X_df.columns:
            X_df['power_to_weight'] = X_df['horsepower'] / (X_df['curb-weight'] / 1000)
        
        # Engine efficiency
        if 'engine-size' in X_df.columns and 'horsepower' in X_df.columns:
            X_df['engine_efficiency'] = X_df['horsepower'] / X_df['engine-size']
        
        # Size score
        if all(col in X_df.columns for col in ['length', 'width', 'height']):
            X_df['size_score'] = X_df['length'] * X_df['width'] * X_df['height']
        
        # Average MPG
        if 'city-mpg' in X_df.columns and 'highway-mpg' in X_df.columns:
            X_df['avg_mpg'] = (X_df['city-mpg'] + X_df['highway-mpg']) / 2
        
        # Bore-stroke ratio
        if 'bore' in X_df.columns and 'stroke' in X_df.columns:
            X_df['bore_stroke_ratio'] = X_df['bore'] / X_df['stroke']
        
        self.feature_names = X_df.columns.tolist()
        return X_df
    
    def get_feature_names_out(self, input_features=None):
        """
        Get output feature names.
        
        Args:
            input_features: Input feature names
            
        Returns:
            List of output feature names
        """
        return self.feature_names if self.feature_names else input_features


class AutomobilePreprocessor:
    """Complete preprocessing pipeline for automobile dataset."""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42,
                 outlier_factor: float = 1.5):
        """
        Initialize preprocessor.
        
        Args:
            test_size: Proportion of dataset for test set
            random_state: Random seed for reproducibility
            outlier_factor: IQR factor for outlier handling
        """
        self.test_size = test_size
        self.random_state = random_state
        self.outlier_factor = outlier_factor
        self.preprocessor = None
        self.feature_names = None
        self.numeric_features = None
        self.categorical_features = None
    
    def prepare_data(self, data: pd.DataFrame, target_col: str = 'price'
                    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data by removing missing targets and separating features.
        
        Args:
            data: Input dataframe
            target_col: Name of target column
            
        Returns:
            Tuple of (features, target)
        """
        # Remove rows with missing target
        data_clean = data.dropna(subset=[target_col]).copy()
        print(f"Samples after removing missing {target_col}: {len(data_clean)}")
        
        # Separate features and target
        X = data_clean.drop(columns=[target_col])
        y = data_clean[target_col]
        
        # Convert target to numeric
        y = pd.to_numeric(y, errors='coerce')
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.
        
        Args:
            X: Features
            y: Target
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        print(f"\nTraining set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test
    
    def apply_feature_engineering(self, X_train: pd.DataFrame, X_test: pd.DataFrame
                                 ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Apply data type conversion and feature engineering.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            Tuple of (X_train_engineered, X_test_engineered)
        """
        # Convert data types
        converter = DataTypeConverter()
        X_train = converter.transform(X_train)
        X_test = converter.transform(X_test)
        
        # Feature engineering
        engineer = FeatureEngineer()
        X_train = engineer.fit_transform(X_train)
        X_test = engineer.transform(X_test)
        
        print(f"Features after engineering: {X_train.shape[1]}")
        
        return X_train, X_test
    
    def build_preprocessing_pipeline(self, X_train: pd.DataFrame
                                    ) -> ColumnTransformer:
        """
        Build preprocessing pipeline with numeric and categorical transformers.
        
        Args:
            X_train: Training features
            
        Returns:
            ColumnTransformer pipeline
        """
        # Identify feature types
        self.numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nNumeric features: {len(self.numeric_features)}")
        print(f"Categorical features: {len(self.categorical_features)}")
        
        # Numeric transformer
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('outlier_handler', OutlierHandler(factor=self.outlier_factor)),
            ('scaler', StandardScaler())
        ])
        
        # Categorical transformer
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False, 
                                    handle_unknown='ignore'))
        ])
        
        # Combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='passthrough'
        )
        
        return preprocessor
    
    def fit_transform_pipeline(self, X_train: pd.DataFrame, X_test: pd.DataFrame
                              ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Fit preprocessing pipeline on training data and transform both sets.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            Tuple of (X_train_transformed, X_test_transformed, feature_names)
        """
        # Build pipeline
        self.preprocessor = self.build_preprocessing_pipeline(X_train)
        
        # Fit and transform
        X_train_transformed = self.preprocessor.fit_transform(X_train)
        X_test_transformed = self.preprocessor.transform(X_test)
        
        # Get feature names
        self.feature_names = self.numeric_features.copy()
        if self.categorical_features:
            cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_features = cat_encoder.get_feature_names_out(self.categorical_features)
            self.feature_names.extend(cat_features.tolist())
        
        print(f"\nTotal features after preprocessing: {len(self.feature_names)}")
        
        return X_train_transformed, X_test_transformed, self.feature_names
    
    def preprocess_pipeline(self, data: pd.DataFrame, target_col: str = 'price'
                           ) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, List[str]]:
        """
        Complete preprocessing pipeline.
        
        Args:
            data: Input dataframe
            target_col: Name of target column
            
        Returns:
            Tuple of (X_train_transformed, X_test_transformed, y_train, y_test, feature_names)
        """
        print("=" * 60)
        print("DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        
        # Prepare data
        X, y = self.prepare_data(data, target_col)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Feature engineering
        X_train, X_test = self.apply_feature_engineering(X_train, X_test)
        
        # Fit and transform
        X_train_transformed, X_test_transformed, feature_names = \
            self.fit_transform_pipeline(X_train, X_test)
        
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETED")
        print("=" * 60)
        
        return X_train_transformed, X_test_transformed, y_train, y_test, feature_names
    
    def transform_new_data(self, X_new: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted pipeline.
        
        Args:
            X_new: New data to transform
            
        Returns:
            Transformed data
        """
        if self.preprocessor is None:
            raise ValueError("Pipeline not fitted. Call preprocess_pipeline first.")
        
        # Apply data type conversion
        converter = DataTypeConverter()
        X_new = converter.transform(X_new)
        
        # Apply feature engineering
        engineer = FeatureEngineer()
        X_new = engineer.transform(X_new)
        
        # Apply preprocessing
        X_new_transformed = self.preprocessor.transform(X_new)
        
        return X_new_transformed