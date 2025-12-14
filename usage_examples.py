"""
Usage examples for the Automobile Price Prediction pipeline.
Demonstrates various ways to use the modular components.
"""

# ============================================================================
# EXAMPLE 1: Run Complete Pipeline
# ============================================================================

def example_complete_pipeline():
    """Run the complete end-to-end pipeline."""
    from main import main
    
    print("Running complete pipeline...")
    results = main()
    
    # Access results
    final_model = results['final_model']
    predictions = results['final_predictions']
    metrics = results['tuned_results']
    
    print(f"\nFinal Model R²: {metrics['r2']:.4f}")
    print(f"Final Model RMSE: ${metrics['rmse']:.2f}")
    

# ============================================================================
# EXAMPLE 2: Custom EDA Only
# ============================================================================

def example_eda_only():
    """Run only exploratory data analysis."""
    from data_loader import load_automobile_data
    from eda import AutomobileEDA
    
    # Load data
    data = load_automobile_data()
    
    # Initialize EDA
    eda = AutomobileEDA(data)
    
    # Run individual analyses
    print("\n1. Identifying column types...")
    numeric_cols, categorical_cols = eda.identify_column_types()
    
    print("\n2. Analyzing missing values...")
    missing_df = eda.analyze_missing_values(visualize=True)
    
    print("\n3. Analyzing target distribution...")
    eda.analyze_target_distribution('price')
    
    print("\n4. Analyzing correlations...")
    correlations = eda.analyze_correlations('price')
    
    print("\n5. Detecting outliers...")
    outliers_df = eda.detect_outliers()
    
    return eda


# ============================================================================
# EXAMPLE 3: Custom Preprocessing
# ============================================================================

def example_custom_preprocessing():
    """Custom preprocessing with specific parameters."""
    from data_loader import load_automobile_data
    from preprocessing import AutomobilePreprocessor
    
    # Load data
    data = load_automobile_data()
    
    # Custom preprocessor settings
    preprocessor = AutomobilePreprocessor(
        test_size=0.25,  # 25% test set
        random_state=123,
        outlier_factor=2.0  # More lenient outlier handling
    )
    
    # Run preprocessing
    X_train, X_test, y_train, y_test, feature_names = \
        preprocessor.preprocess_pipeline(data, target_col='price')
    
    print(f"\nFeatures created: {len(feature_names)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    return preprocessor, X_train, X_test, y_train, y_test, feature_names


# ============================================================================
# EXAMPLE 4: Train Specific Models Only
# ============================================================================

def example_specific_models():
    """Train only specific models."""
    from data_loader import load_automobile_data
    from preprocessing import AutomobilePreprocessor
    from model import AutomobileModelTrainer
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    
    # Prepare data
    data = load_automobile_data()
    preprocessor = AutomobilePreprocessor()
    X_train, X_test, y_train, y_test, _ = \
        preprocessor.preprocess_pipeline(data)
    
    # Initialize trainer with only desired models
    trainer = AutomobileModelTrainer(random_state=42)
    trainer.models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    # Train
    results = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Compare
    comparison_df = trainer.create_comparison_dataframe()
    print("\nModel Comparison:")
    print(comparison_df)
    
    return trainer


# ============================================================================
# EXAMPLE 5: Advanced Hyperparameter Tuning
# ============================================================================

def example_advanced_tuning():
    """Advanced hyperparameter tuning with custom grid."""
    from data_loader import load_automobile_data
    from preprocessing import AutomobilePreprocessor
    from hyperparameter_tuning import HyperparameterTuner
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Prepare data
    data = load_automobile_data()
    preprocessor = AutomobilePreprocessor()
    X_train, X_test, y_train, y_test, feature_names = \
        preprocessor.preprocess_pipeline(data)
    
    # Initialize tuner
    tuner = HyperparameterTuner(random_state=42)
    
    # Custom parameter grid for Gradient Boosting
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5, 10],
        'subsample': [0.8, 0.9, 1.0]
    }
    
    # Tune with random search (faster for large grids)
    print("Tuning Gradient Boosting with Random Search...")
    tuner.tune_model(
        model=GradientBoostingRegressor(random_state=42),
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        cv=5,
        search_type='random',
        n_iter=20  # Try 20 random combinations
    )
    
    # Evaluate
    results = tuner.evaluate_tuned_model(X_test, y_test)
    
    # Visualize
    tuner.visualize_final_model(y_test)
    tuner.plot_cv_results()
    
    # Get top CV results
    top_results = tuner.get_cv_results_dataframe(top_n=5)
    print("\nTop 5 Parameter Combinations:")
    print(top_results)
    
    return tuner


# ============================================================================
# EXAMPLE 6: Make Predictions on New Data
# ============================================================================

def example_predict_new_data():
    """Load trained model and make predictions on new data."""
    from hyperparameter_tuning import HyperparameterTuner
    from preprocessing import AutomobilePreprocessor
    import pandas as pd
    import numpy as np
    
    # Load saved model
    tuner = HyperparameterTuner()
    model = tuner.load_model('final_model.pkl')
    
    # Create sample new data (in practice, this would come from user input)
    new_data = pd.DataFrame({
        'symboling': [2],
        'normalized-losses': [150],
        'make': ['toyota'],
        'fuel-type': ['gas'],
        'aspiration': ['std'],
        'num-of-doors': ['four'],
        'body-style': ['sedan'],
        'drive-wheels': ['fwd'],
        'engine-location': ['front'],
        'wheel-base': [102.4],
        'length': [175.6],
        'width': [66.5],
        'height': [54.1],
        'curb-weight': [2548],
        'engine-type': ['ohc'],
        'num-of-cylinders': ['four'],
        'engine-size': [146],
        'fuel-system': ['mpfi'],
        'bore': [3.62],
        'stroke': [3.5],
        'compression-ratio': [9.3],
        'horsepower': [116],
        'peak-rpm': [5200],
        'city-mpg': [24],
        'highway-mpg': [30]
    })
    
    # Note: In practice, you'd need to load and use the same preprocessor
    # that was used during training
    # For this example, we'll show the concept
    
    print("Sample prediction concept:")
    print("1. Load the saved preprocessor")
    print("2. Transform new data using preprocessor.transform_new_data()")
    print("3. Make predictions using model.predict()")
    print("\nNew data shape:", new_data.shape)


# ============================================================================
# EXAMPLE 7: Compare Multiple Tuning Strategies
# ============================================================================

def example_compare_tuning_strategies():
    """Compare different hyperparameter tuning strategies."""
    from data_loader import load_automobile_data
    from preprocessing import AutomobilePreprocessor
    from hyperparameter_tuning import HyperparameterTuner
    from sklearn.ensemble import RandomForestRegressor
    
    # Prepare data
    data = load_automobile_data()
    preprocessor = AutomobilePreprocessor()
    X_train, X_test, y_train, y_test, _ = \
        preprocessor.preprocess_pipeline(data)
    
    # Strategy 1: Small grid, exhaustive search
    print("\n=== Strategy 1: Small Grid Search ===")
    tuner1 = HyperparameterTuner(random_state=42)
    small_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 15]
    }
    tuner1.tune_model(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        small_grid, X_train, y_train, search_type='grid'
    )
    results1 = tuner1.evaluate_tuned_model(X_test, y_test)
    
    # Strategy 2: Large grid, random search
    print("\n=== Strategy 2: Large Grid Random Search ===")
    tuner2 = HyperparameterTuner(random_state=42)
    large_grid = {
        'n_estimators': [50, 100, 150, 200, 250],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    tuner2.tune_model(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        large_grid, X_train, y_train, 
        search_type='random', n_iter=20
    )
    results2 = tuner2.evaluate_tuned_model(X_test, y_test)
    
    # Compare
    print("\n=== Comparison ===")
    print(f"Strategy 1 - R²: {results1['r2']:.4f}, RMSE: ${results1['rmse']:.2f}")
    print(f"Strategy 2 - R²: {results2['r2']:.4f}, RMSE: ${results2['rmse']:.2f}")


# ============================================================================
# EXAMPLE 8: Feature Importance Analysis
# ============================================================================

def example_feature_importance_analysis():
    """Detailed feature importance analysis."""
    from data_loader import load_automobile_data
    from preprocessing import AutomobilePreprocessor
    from model import AutomobileModelTrainer
    
    # Prepare data
    data = load_automobile_data()
    preprocessor = AutomobilePreprocessor()
    X_train, X_test, y_train, y_test, feature_names = \
        preprocessor.preprocess_pipeline(data)
    
    # Train Random Forest
    trainer = AutomobileModelTrainer(random_state=42)
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Get feature importance
    importance_df = trainer.get_feature_importance(
        feature_names, 
        model_name='Random Forest',
        top_n=20
    )
    
    # Analyze top features
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))
    
    # Calculate cumulative importance
    importance_df['cumulative_importance'] = \
        importance_df['importance'].cumsum()
    
    # Find features contributing to 80% of importance
    n_features_80pct = (importance_df['cumulative_importance'] <= 0.8).sum()
    print(f"\nNumber of features for 80% importance: {n_features_80pct}")
    
    return importance_df


# ============================================================================
# Main execution
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("AUTOMOBILE PRICE PREDICTION - USAGE EXAMPLES")
    print("="*80)
    
    print("\n Choose an example to run:")
    print("1. Complete Pipeline")
    print("2. EDA Only")
    print("3. Custom Preprocessing")
    print("4. Specific Models")
    print("5. Advanced Tuning")
    print("6. Predict New Data")
    print("7. Compare Tuning Strategies")
    print("8. Feature Importance Analysis")
    
    choice = input("\nEnter choice (1-8): ")
    
    examples = {
        '1': example_complete_pipeline,
        '2': example_eda_only,
        '3': example_custom_preprocessing,
        '4': example_specific_models,
        '5': example_advanced_tuning,
        '6': example_predict_new_data,
        '7': example_compare_tuning_strategies,
        '8': example_feature_importance_analysis
    }
    
    if choice in examples:
        examples[choice]()
    else:
        print("Invalid choice!")