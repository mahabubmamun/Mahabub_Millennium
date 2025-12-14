"""
Configuration file for the Automobile Price Prediction pipeline.
Centralized configuration for easy parameter management.
"""

# DATA CONFIGURATION

DATA_CONFIG = {
    'target_column': 'price',
    'dataset_id': 10,  # UCI repository ID
    'backup_url': 'https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data'
}


# PREPROCESSING CONFIGURATION

PREPROCESSING_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'outlier_factor': 1.5,
    'numeric_imputation_strategy': 'median',
    'categorical_imputation_strategy': 'constant',
    'categorical_fill_value': 'missing',
    'scaling_method': 'standard'  # 'standard', 'minmax', or 'robust'
}


# MODEL CONFIGURATION

MODEL_CONFIG = {
    'random_state': 42,
    'cv_folds': 5,
    'scoring_metric': 'r2',
    'n_jobs': -1  # Use all CPU cores
}

# Individual model parameters
LINEAR_REGRESSION_PARAMS = {}

RIDGE_PARAMS = {
    'alpha': 1.0
}

LASSO_PARAMS = {
    'alpha': 1.0
}

ELASTICNET_PARAMS = {
    'alpha': 1.0,
    'l1_ratio': 0.5
}

DECISION_TREE_PARAMS = {
    'max_depth': 10,
    'random_state': 42
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'random_state': 42,
    'n_jobs': -1
}

GRADIENT_BOOSTING_PARAMS = {
    'n_estimators': 100,
    'random_state': 42
}


# HYPERPARAMETER TUNING CONFIGURATION

TUNING_CONFIG = {
    'cv_folds': 5,
    'scoring': 'r2',
    'search_type': 'grid',  # 'grid' or 'random'
    'n_iter': 50,  # For random search
    'verbose': 1,
    'n_jobs': -1
}

# Parameter grids for hyperparameter tuning
PARAM_GRIDS = {
    'Random Forest': {
        'n_estimators': [100, 200],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    },
    'Gradient Boosting': {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5],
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
        'min_samples_leaf': [1, 2, 4]
    }
}

# Large parameter grids for extensive search
LARGE_PARAM_GRIDS = {
    'Random Forest': {
        'n_estimators': [50, 100, 150, 200, 250, 300],
        'max_depth': [5, 10, 15, 20, 25, None],
        'min_samples_split': [2, 5, 10, 15],
        'min_samples_leaf': [1, 2, 4, 8],
        'max_features': ['sqrt', 'log2', None],
        'bootstrap': [True, False]
    },
    'Gradient Boosting': {
        'n_estimators': [50, 100, 150, 200, 250],
        'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 4, 5, 6, 7, 8],
        'min_samples_split': [2, 5, 10, 15],
        'min_samples_leaf': [1, 2, 4, 8],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'max_features': ['sqrt', 'log2', None]
    }
}


# VISUALIZATION CONFIGURATION

VISUALIZATION_CONFIG = {
    'figure_size_small': (10, 6),
    'figure_size_medium': (14, 8),
    'figure_size_large': (16, 12),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid',
    'color_palette': 'Set2',
    'save_figures': False,
    'figure_format': 'png',
    'figures_dir': 'figures/'
}


# FEATURE ENGINEERING CONFIGURATION

FEATURE_ENGINEERING_CONFIG = {
    'create_power_to_weight': True,
    'create_engine_efficiency': True,
    'create_size_score': True,
    'create_avg_mpg': True,
    'create_bore_stroke_ratio': True,
    'create_interaction_features': False,  # Advanced feature interactions
    'polynomial_features': False,  # Polynomial feature expansion
    'polynomial_degree': 2
}


# LOGGING CONFIGURATION

LOGGING_CONFIG = {
    'log_level': 'INFO',  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    'log_to_file': False,
    'log_file': 'pipeline.log',
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
}


# MODEL PERSISTENCE CONFIGURATION

PERSISTENCE_CONFIG = {
    'models_dir': 'saved_models/',
    'final_model_name': 'final_model.pkl',
    'preprocessor_name': 'preprocessor.pkl',
    'save_cv_results': True,
    'cv_results_name': 'cv_results.csv'
}


# EVALUATION CONFIGURATION

EVALUATION_CONFIG = {
    'metrics': ['r2', 'rmse', 'mae', 'mape'],
    'show_sample_predictions': 10,
    'confidence_interval': 0.95,
    'generate_report': True,
    'report_format': 'html'  # 'html', 'pdf', or 'markdown'
}


# HELPER FUNCTIONS

def get_config(config_name: str) -> dict:
    """
    Get a specific configuration dictionary.
    
    Args:
        config_name: Name of the configuration
        
    Returns:
        Configuration dictionary
    """
    configs = {
        'data': DATA_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'model': MODEL_CONFIG,
        'tuning': TUNING_CONFIG,
        'visualization': VISUALIZATION_CONFIG,
        'feature_engineering': FEATURE_ENGINEERING_CONFIG,
        'logging': LOGGING_CONFIG,
        'persistence': PERSISTENCE_CONFIG,
        'evaluation': EVALUATION_CONFIG
    }
    
    return configs.get(config_name, {})


def update_config(config_name: str, updates: dict) -> None:
    """
    Update a configuration with new values.
    
    Args:
        config_name: Name of the configuration to update
        updates: Dictionary of updates
    """
    configs = {
        'data': DATA_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'model': MODEL_CONFIG,
        'tuning': TUNING_CONFIG,
        'visualization': VISUALIZATION_CONFIG,
        'feature_engineering': FEATURE_ENGINEERING_CONFIG,
        'logging': LOGGING_CONFIG,
        'persistence': PERSISTENCE_CONFIG,
        'evaluation': EVALUATION_CONFIG
    }
    
    if config_name in configs:
        configs[config_name].update(updates)
        print(f"✓ Updated {config_name} configuration")
    else:
        print(f"✗ Configuration '{config_name}' not found")


def print_all_configs() -> None:
    """Print all configurations."""
    print("\n" + "="*80)
    print("PIPELINE CONFIGURATION")
    print("="*80)
    
    configs = {
        'Data': DATA_CONFIG,
        'Preprocessing': PREPROCESSING_CONFIG,
        'Model': MODEL_CONFIG,
        'Tuning': TUNING_CONFIG,
        'Visualization': VISUALIZATION_CONFIG,
        'Feature Engineering': FEATURE_ENGINEERING_CONFIG,
        'Logging': LOGGING_CONFIG,
        'Persistence': PERSISTENCE_CONFIG,
        'Evaluation': EVALUATION_CONFIG
    }
    
    for name, config in configs.items():
        print(f"\n{name} Configuration:")
        print("-" * 40)
        for key, value in config.items():
            print(f"  {key}: {value}")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    # Print all configurations when run directly
    print_all_configs()