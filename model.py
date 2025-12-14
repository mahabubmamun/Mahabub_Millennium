"""
Model training and evaluation module for automobile price prediction.
Handles multiple regression models, training, evaluation, and comparison.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score
from typing import Dict, Tuple, List, Any


class AutomobileModelTrainer:
    """Class to train and evaluate multiple regression models."""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize model trainer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = self._initialize_models()
        self.results = {}
        self.best_model_name = None
        self.comparison_df = None
    
    def _initialize_models(self) -> Dict:
        """
        Initialize all regression models.
        
        Returns:
            Dictionary of model name to model instance
        """
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'ElasticNet': ElasticNet(alpha=1.0, l1_ratio=0.5),
            'Decision Tree': DecisionTreeRegressor(
                random_state=self.random_state, 
                max_depth=10
            ),
            'Random Forest': RandomForestRegressor(
                n_estimators=100, 
                random_state=self.random_state, 
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100, 
                random_state=self.random_state
            ),
        }
        return models
    
    def add_model(self, name: str, model: Any) -> None:
        """
        Add a custom model to the trainer.
        
        Args:
            name: Name of the model
            model: Scikit-learn compatible model instance
        """
        self.models[name] = model
        print(f"Added model: {name}")
    
    def train_single_model(self, name: str, model: Any,
                          X_train: np.ndarray, y_train: pd.Series,
                          X_test: np.ndarray, y_test: pd.Series,
                          cv_folds: int = 5) -> Dict:
        """
        Train and evaluate a single model.
        
        Args:
            name: Model name
            model: Model instance
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary containing model results
        """
        print(f"Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=cv_folds, scoring='r2', n_jobs=-1
        )
        
        result = {
            'model': model,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std(),
            'predictions': y_test_pred
        }
        
        print(f"  Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        print(f"  Test RMSE: ${test_rmse:.2f} | Test MAE: ${test_mae:.2f}")
        print(f"  CV R² (mean±std): {cv_scores.mean():.4f}±{cv_scores.std():.4f}\n")
        
        return result
    
    def train_all_models(self, X_train: np.ndarray, y_train: pd.Series,
                        X_test: np.ndarray, y_test: pd.Series,
                        cv_folds: int = 5) -> Dict:
        """
        Train and evaluate all models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of all model results
        """
        print("=" * 60)
        print("MODEL TRAINING AND EVALUATION")
        print("=" * 60 + "\n")
        
        self.results = {}
        
        for name, model in self.models.items():
            self.results[name] = self.train_single_model(
                name, model, X_train, y_train, X_test, y_test, cv_folds
            )
        
        print("=" * 60)
        print("ALL MODELS TRAINED")
        print("=" * 60 + "\n")
        
        return self.results
    
    def create_comparison_dataframe(self) -> pd.DataFrame:
        """
        Create a comparison dataframe of all model results.
        
        Returns:
            DataFrame with model comparison metrics
        """
        if not self.results:
            raise ValueError("No results available. Train models first.")
        
        comparison_data = []
        for name, result in self.results.items():
            comparison_data.append({
                'Model': name,
                'Train R²': result['train_r2'],
                'Test R²': result['test_r2'],
                'Test RMSE': result['test_rmse'],
                'Test MAE': result['test_mae'],
                'CV R² Mean': result['cv_r2_mean'],
                'CV R² Std': result['cv_r2_std']
            })
        
        self.comparison_df = pd.DataFrame(comparison_data).sort_values(
            'Test R²', ascending=False
        )
        
        return self.comparison_df
    
    def get_best_model(self) -> Tuple[str, Any, Dict]:
        """
        Get the best performing model based on Test R².
        
        Returns:
            Tuple of (model_name, model_instance, model_results)
        """
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        self.best_model_name = self.comparison_df.iloc[0]['Model']
        best_model = self.results[self.best_model_name]['model']
        best_results = self.results[self.best_model_name]
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"{'='*60}")
        print(f"Test R²: {self.comparison_df.iloc[0]['Test R²']:.4f}")
        print(f"Test RMSE: ${self.comparison_df.iloc[0]['Test RMSE']:.2f}")
        print(f"Test MAE: ${self.comparison_df.iloc[0]['Test MAE']:.2f}")
        print(f"CV R² Mean: {self.comparison_df.iloc[0]['CV R² Mean']:.4f}")
        print(f"{'='*60}\n")
        
        return self.best_model_name, best_model, best_results
    
    def visualize_model_comparison(self, y_test: pd.Series) -> None:
        """
        Create comprehensive visualization of model comparison.
        
        Args:
            y_test: Test target values
        """
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        if self.best_model_name is None:
            self.get_best_model()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # R² Comparison
        axes[0, 0].barh(self.comparison_df['Model'], 
                       self.comparison_df['Test R²'], 
                       color='steelblue')
        axes[0, 0].set_xlabel('R² Score')
        axes[0, 0].set_title('Model R² Score Comparison (Test Set)', 
                            fontsize=14, fontweight='bold')
        axes[0, 0].set_xlim([0, 1])
        axes[0, 0].grid(axis='x', alpha=0.3)
        
        # RMSE Comparison
        axes[0, 1].barh(self.comparison_df['Model'], 
                       self.comparison_df['Test RMSE'], 
                       color='coral')
        axes[0, 1].set_xlabel('RMSE ($)')
        axes[0, 1].set_title('Model RMSE Comparison (Test Set)', 
                            fontsize=14, fontweight='bold')
        axes[0, 1].grid(axis='x', alpha=0.3)
        
        # CV Score Comparison
        axes[1, 0].barh(self.comparison_df['Model'], 
                       self.comparison_df['CV R² Mean'], 
                       color='seagreen')
        axes[1, 0].set_xlabel('Cross-Validation R²')
        axes[1, 0].set_title('Cross-Validation R² Score (5-fold)', 
                            fontsize=14, fontweight='bold')
        axes[1, 0].set_xlim([0, 1])
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Prediction vs Actual for best model
        y_pred_best = self.results[self.best_model_name]['predictions']
        axes[1, 1].scatter(y_test, y_pred_best, alpha=0.6, color='purple', s=50)
        axes[1, 1].plot([y_test.min(), y_test.max()],
                       [y_test.min(), y_test.max()],
                       'r--', lw=2, label='Perfect Prediction')
        axes[1, 1].set_xlabel('Actual Price ($)', fontsize=12)
        axes[1, 1].set_ylabel('Predicted Price ($)', fontsize=12)
        axes[1, 1].set_title(f'Predictions: {self.best_model_name}', 
                            fontsize=14, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_residuals(self, y_test: pd.Series, model_name: str = None) -> None:
        """
        Plot residual analysis for a specific model.
        
        Args:
            y_test: Test target values
            model_name: Name of model to analyze (uses best if None)
        """
        if model_name is None:
            if self.best_model_name is None:
                self.get_best_model()
            model_name = self.best_model_name
        
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        y_pred = self.results[model_name]['predictions']
        residuals = y_test - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residual plot
        axes[0].scatter(y_pred, residuals, alpha=0.6, color='blue')
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Predicted Price ($)', fontsize=12)
        axes[0].set_ylabel('Residuals ($)', fontsize=12)
        axes[0].set_title(f'Residual Plot: {model_name}', 
                         fontsize=14, fontweight='bold')
        axes[0].grid(alpha=0.3)
        
        # Histogram of residuals
        axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='green')
        axes[1].set_xlabel('Residuals ($)', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title(f'Residual Distribution: {model_name}', 
                         fontsize=14, fontweight='bold')
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_feature_importance(self, feature_names: List[str], 
                              model_name: str = None, 
                              top_n: int = 15) -> pd.DataFrame:
        """
        Get feature importance for tree-based models.
        
        Args:
            feature_names: List of feature names
            model_name: Name of model (uses best if None)
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances
        """
        if model_name is None:
            if self.best_model_name is None:
                self.get_best_model()
            model_name = self.best_model_name
        
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        model = self.results[model_name]['model']
        
        # Check if model has feature_importances_
        if not hasattr(model, 'feature_importances_'):
            print(f"Model '{model_name}' does not support feature importance")
            return None
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Plot
        plt.figure(figsize=(10, 8))
        top_features = importance_df.head(top_n)
        plt.barh(top_features['feature'], top_features['importance'], color='steelblue')
        plt.xlabel('Importance', fontsize=12)
        plt.title(f'Top {top_n} Feature Importances: {model_name}', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def print_summary(self) -> None:
        """Print a comprehensive summary of all models."""
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        print(self.comparison_df.to_string(index=False))
        print("="*80 + "\n")