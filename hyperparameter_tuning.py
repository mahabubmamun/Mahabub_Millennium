"""
Hyperparameter tuning module for automobile price prediction.
Handles grid search, model optimization, and final model evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from typing import Dict, Tuple, Any, Optional


class HyperparameterTuner:
    """Class to perform hyperparameter tuning and final model evaluation."""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize hyperparameter tuner.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.grid_search = None
        self.best_model = None
        self.best_params = None
        self.best_score = None
        self.tuned_results = {}
    
    def get_default_param_grids(self) -> Dict[str, Dict]:
        """
        Get default parameter grids for common models.
        
        Returns:
            Dictionary of model names to parameter grids
        """
        param_grids = {
            'Random Forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            },
            'Gradient Boosting': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2],
                'subsample': [0.8, 1.0]
            },
            'Ridge': {
                'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]
            },
            'Lasso': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
            },
            'ElasticNet': {
                'alpha': [0.1, 1.0, 10.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            },
            'Decision Tree': {
                'max_depth': [5, 10, 15, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }
        }
        return param_grids
    
    def tune_model(self, model: Any, param_grid: Dict,
                  X_train: np.ndarray, y_train: pd.Series,
                  cv: int = 5, scoring: str = 'r2',
                  search_type: str = 'grid',
                  n_iter: int = 50,
                  verbose: int = 1) -> GridSearchCV:
        """
        Perform hyperparameter tuning using grid search or random search.
        
        Args:
            model: Model to tune
            param_grid: Parameter grid or distribution
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds
            scoring: Scoring metric
            search_type: 'grid' or 'random'
            n_iter: Number of iterations for random search
            verbose: Verbosity level
            
        Returns:
            Fitted GridSearchCV or RandomizedSearchCV object
        """
        n_combinations = np.prod([len(v) for v in param_grid.values()])
        
        print(f"\nPerforming {search_type.upper()} Search with {cv}-fold cross-validation...")
        print(f"Testing {n_combinations if search_type == 'grid' else n_iter} parameter combinations")
        
        if search_type == 'grid':
            search = GridSearchCV(
                model,
                param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                verbose=verbose,
                return_train_score=True
            )
        elif search_type == 'random':
            search = RandomizedSearchCV(
                model,
                param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                verbose=verbose,
                random_state=self.random_state,
                return_train_score=True
            )
        else:
            raise ValueError("search_type must be 'grid' or 'random'")
        
        # Fit search
        search.fit(X_train, y_train)
        
        # Store results
        self.grid_search = search
        self.best_model = search.best_estimator_
        self.best_params = search.best_params_
        self.best_score = search.best_score_
        
        print(f"\n✓ Best parameters: {self.best_params}")
        print(f"✓ Best CV {scoring.upper()} score: {self.best_score:.4f}")
        
        return search
    
    def evaluate_tuned_model(self, X_test: np.ndarray, y_test: pd.Series,
                           base_score: Optional[float] = None) -> Dict:
        """
        Evaluate tuned model on test set.
        
        Args:
            X_test: Test features
            y_test: Test target
            base_score: Base model score for comparison
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.best_model is None:
            raise ValueError("No tuned model available. Run tune_model first.")
        
        # Predictions
        y_pred = self.best_model.predict(X_test)
        
        # Metrics
        test_r2 = r2_score(y_test, y_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_mae = mean_absolute_error(y_test, y_pred)
        test_mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        self.tuned_results = {
            'predictions': y_pred,
            'r2': test_r2,
            'rmse': test_rmse,
            'mae': test_mae,
            'mape': test_mape
        }
        
        print(f"\nTuned Model Performance on Test Set:")
        print(f"  R² Score: {test_r2:.4f}")
        print(f"  RMSE: ${test_rmse:.2f}")
        print(f"  MAE: ${test_mae:.2f}")
        print(f"  MAPE: {test_mape:.2f}%")
        
        # Compare with base model
        if base_score is not None:
            improvement = test_r2 - base_score
            improvement_pct = (improvement / base_score) * 100
            print(f"\nImprovement over base model:")
            print(f"  R² improvement: {improvement:.4f} ({improvement_pct:.2f}%)")
        
        return self.tuned_results
    
    def get_cv_results_dataframe(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get cross-validation results as dataframe.
        
        Args:
            top_n: Number of top results to return
            
        Returns:
            DataFrame with CV results
        """
        if self.grid_search is None:
            raise ValueError("No grid search results available.")
        
        cv_results = pd.DataFrame(self.grid_search.cv_results_)
        cv_results = cv_results.sort_values('rank_test_score')
        
        # Select relevant columns
        cols = ['params', 'mean_test_score', 'std_test_score', 
                'mean_train_score', 'std_train_score', 'rank_test_score']
        
        return cv_results[cols].head(top_n)
    
    def print_sample_predictions(self, y_test: pd.Series, n_samples: int = 10) -> pd.DataFrame:
        """
        Print sample predictions comparison.
        
        Args:
            y_test: Test target values
            n_samples: Number of samples to display
            
        Returns:
            DataFrame with prediction comparison
        """
        if 'predictions' not in self.tuned_results:
            raise ValueError("No predictions available. Run evaluate_tuned_model first.")
        
        predictions = self.tuned_results['predictions']
        
        print(f"\nSample Predictions (First {n_samples} test samples):")
        
        comparison = pd.DataFrame({
            'Actual Price': y_test.values[:n_samples],
            'Predicted Price': predictions[:n_samples],
            'Difference': y_test.values[:n_samples] - predictions[:n_samples],
            'Error %': np.abs((y_test.values[:n_samples] - predictions[:n_samples]) / 
                            y_test.values[:n_samples]) * 100
        })
        
        print(comparison.to_string(index=True))
        
        return comparison
    
    def visualize_final_model(self, y_test: pd.Series) -> None:
        """
        Create comprehensive visualization of final model performance.
        
        Args:
            y_test: Test target values
        """
        if 'predictions' not in self.tuned_results:
            raise ValueError("No predictions available. Run evaluate_tuned_model first.")
        
        predictions = self.tuned_results['predictions']
        errors = y_test - predictions
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Scatter plot: Actual vs Predicted
        axes[0].scatter(y_test, predictions, alpha=0.6, s=80, color='purple', 
                       edgecolors='black', linewidth=0.5)
        axes[0].plot([y_test.min(), y_test.max()], 
                    [y_test.min(), y_test.max()], 
                    'r--', lw=3, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Price ($)', fontsize=14)
        axes[0].set_ylabel('Predicted Price ($)', fontsize=14)
        axes[0].set_title('Final Model: Actual vs Predicted Prices', 
                         fontsize=16, fontweight='bold')
        axes[0].legend(fontsize=12)
        axes[0].grid(alpha=0.3)
        
        # Histogram: Error distribution
        axes[1].hist(errors, bins=25, edgecolor='black', alpha=0.7, color='teal')
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=3)
        axes[1].set_xlabel('Prediction Error ($)', fontsize=14)
        axes[1].set_ylabel('Frequency', fontsize=14)
        axes[1].set_title('Distribution of Prediction Errors', 
                         fontsize=16, fontweight='bold')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_cv_results(self) -> None:
        """Plot cross-validation results."""
        if self.grid_search is None:
            raise ValueError("No grid search results available.")
        
        cv_results = pd.DataFrame(self.grid_search.cv_results_)
        
        # Sort by test score
        cv_results = cv_results.sort_values('mean_test_score', ascending=False).head(20)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Test vs Train scores
        x_pos = np.arange(len(cv_results))
        axes[0].barh(x_pos, cv_results['mean_test_score'], 
                    alpha=0.7, color='steelblue', label='Test Score')
        axes[0].barh(x_pos, cv_results['mean_train_score'], 
                    alpha=0.5, color='coral', label='Train Score')
        axes[0].set_xlabel('Score', fontsize=12)
        axes[0].set_ylabel('Configuration', fontsize=12)
        axes[0].set_title('Top 20 CV Configurations: Train vs Test Scores', 
                         fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Score distribution
        axes[1].hist(self.grid_search.cv_results_['mean_test_score'], 
                    bins=30, edgecolor='black', alpha=0.7, color='green')
        axes[1].axvline(x=self.best_score, color='r', linestyle='--', 
                       linewidth=3, label=f'Best Score: {self.best_score:.4f}')
        axes[1].set_xlabel('Mean Test Score', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Distribution of CV Test Scores', 
                         fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def print_final_summary(self) -> None:
        """Print comprehensive summary of final model."""
        if self.best_model is None:
            raise ValueError("No tuned model available.")
        
        print("\n" + "="*80)
        print("FINAL MODEL SUMMARY")
        print("="*80)
        print(f"\nModel: {type(self.best_model).__name__}")
        print(f"\nBest Parameters:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")
        
        print(f"\nPerformance Metrics:")
        print(f"  Best CV Score: {self.best_score:.4f}")
        if self.tuned_results:
            print(f"  Test R² Score: {self.tuned_results['r2']:.4f}")
            print(f"  Test RMSE: ${self.tuned_results['rmse']:.2f}")
            print(f"  Test MAE: ${self.tuned_results['mae']:.2f}")
            print(f"  Test MAPE: {self.tuned_results['mape']:.2f}%")
        
        print("="*80 + "\n")
    
    def save_model(self, filepath: str) -> None:
        """
        Save the best model to file.
        
        Args:
            filepath: Path to save the model
        """
        import joblib
        
        if self.best_model is None:
            raise ValueError("No model to save. Run tune_model first.")
        
        joblib.dump(self.best_model, filepath)
        print(f"✓ Model saved to: {filepath}")
    
    def load_model(self, filepath: str) -> Any:
        """
        Load a saved model.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            Loaded model
        """
        import joblib
        
        self.best_model = joblib.load(filepath)
        print(f"✓ Model loaded from: {filepath}")
        return self.best_model