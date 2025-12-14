"""
Main script - Complete ML Pipeline for Automobile Price Prediction.
Includes data loading, EDA, preprocessing, model training, and hyperparameter tuning.
"""

from data_loader import load_automobile_data
from eda import AutomobileEDA
from preprocessing import AutomobilePreprocessor
from model import AutomobileModelTrainer
from hyperparameter_tuning import HyperparameterTuner
from sklearn.ensemble import RandomForestRegressor


def main():
    """
    Execute complete machine learning pipeline.
    
    Pipeline steps:
    1. Data Loading
    2. Exploratory Data Analysis
    3. Data Preprocessing
    4. Model Training & Comparison
    5. Hyperparameter Tuning
    6. Final Model Evaluation
    """
    
    print("\n" + "="*80)
    print(" AUTOMOBILE PRICE PREDICTION - COMPLETE ML PIPELINE")
    print("="*80 + "\n")
    
    # STEP 1: DATA LOADING

    print("="*80)
    print("STEP 1: DATA LOADING")
    print("="*80 + "\n")
    
    data = load_automobile_data()
    print(f"\n✓ Dataset shape: {data.shape}")
    print(f"✓ First few rows:")
    print(data.head())
    
    # STEP 2: EXPLORATORY DATA ANALYSIS
    print("\n" + "="*80)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*80 + "\n")
    
    eda = AutomobileEDA(data)
    eda_results = eda.run_full_eda(target_col='price')
    
    print("\n✓ EDA Summary:")
    print(f"  - Numeric features: {len(eda_results['numeric_cols'])}")
    print(f"  - Categorical features: {len(eda_results['categorical_cols'])}")
    print(f"  - Features with missing values: {len(eda_results['missing_values'])}")
    print(f"  - Features with outliers: {len(eda_results['outliers'])}")
    
    # STEP 3: DATA PREPROCESSING
    print("\n" + "="*80)
    print("STEP 3: DATA PREPROCESSING")
    print("="*80 + "\n")
    
    preprocessor = AutomobilePreprocessor(
        test_size=0.2,
        random_state=42,
        outlier_factor=1.5
    )
    
    X_train, X_test, y_train, y_test, feature_names = \
        preprocessor.preprocess_pipeline(data, target_col='price')
    
    print("\n✓ Preprocessing Summary:")
    print(f"  - Training samples: {X_train.shape[0]}")
    print(f"  - Test samples: {X_test.shape[0]}")
    print(f"  - Total features: {X_train.shape[1]}")
    
    # STEP 4: MODEL TRAINING & COMPARISON
    print("\n" + "="*80)
    print("STEP 4: MODEL TRAINING & COMPARISON")
    print("="*80 + "\n")
    
    trainer = AutomobileModelTrainer(random_state=42)
    
    # Train all models
    results = trainer.train_all_models(
        X_train, y_train, X_test, y_test, cv_folds=5
    )
    
    # Create comparison dataframe
    comparison_df = trainer.create_comparison_dataframe()
    
    # Print summary
    trainer.print_summary()
    
    # Get best model
    best_model_name, best_model, best_results = trainer.get_best_model()
    
    # Visualizations
    print("\n✓ Generating model comparison visualizations...")
    trainer.visualize_model_comparison(y_test)
    
    print(f"\n✓ Generating residual plots for {best_model_name}...")
    trainer.plot_residuals(y_test)
    
    print(f"\n✓ Generating feature importance for {best_model_name}...")
    feature_importance = trainer.get_feature_importance(feature_names, top_n=15)
    
    if feature_importance is not None:
        print(f"\nTop 10 Important Features:")
        print(feature_importance.head(10))
    
    # STEP 5: HYPERPARAMETER TUNING
    print("\n" + "="*80)
    print("STEP 5: HYPERPARAMETER TUNING")
    print("="*80 + "\n")
    
    # Initialize tuner
    tuner = HyperparameterTuner(random_state=42)
    
    # Define parameter grid for Random Forest (usually the best performer)
    param_grid_rf = {
        'n_estimators': [100, 200],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    # Perform grid search
    print("Tuning Random Forest model...")
    grid_search = tuner.tune_model(
        model=RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid=param_grid_rf,
        X_train=X_train,
        y_train=y_train,
        cv=5,
        scoring='r2',
        search_type='grid',
        verbose=1
    )
    
    # STEP 6: FINAL MODEL EVALUATION
    print("\n" + "="*80)
    print("STEP 6: FINAL MODEL EVALUATION")
    print("="*80 + "\n")
    
    # Evaluate tuned model
    base_r2 = best_results['test_r2']
    tuned_results = tuner.evaluate_tuned_model(X_test, y_test, base_score=base_r2)
    
    # Print sample predictions
    prediction_comparison = tuner.print_sample_predictions(y_test, n_samples=10)
    
    # Visualize final model
    print("\n✓ Generating final model visualizations...")
    tuner.visualize_final_model(y_test)
    
    # Plot CV results
    print("\n✓ Generating cross-validation results...")
    tuner.plot_cv_results()
    
    # Print final summary
    tuner.print_final_summary()
    
    # PIPELINE COMPLETION SUMMARY
    print("="*80)
    print(" PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print("\n FINAL RESULTS:")
    print(f"\n  Best Base Model: {best_model_name}")
    print(f"    - Test R²: {best_results['test_r2']:.4f}")
    print(f"    - Test RMSE: ${best_results['test_rmse']:.2f}")
    print(f"    - Test MAE: ${best_results['test_mae']:.2f}")
    
    print(f"\n  Tuned Model: Random Forest (Optimized)")
    print(f"    - Test R²: {tuned_results['r2']:.4f}")
    print(f"    - Test RMSE: ${tuned_results['rmse']:.2f}")
    print(f"    - Test MAE: ${tuned_results['mae']:.2f}")
    print(f"    - Test MAPE: {tuned_results['mape']:.2f}%")
    
    improvement = tuned_results['r2'] - base_r2
    print(f"\n  R² Improvement: {improvement:.4f} ({(improvement/base_r2)*100:.2f}%)")
    
    print("\n" + "="*80 + "\n")
    
    # Optional: Save the final model
    print(" Saving final model...")
    tuner.save_model('final_model.pkl')
    
    # Return all results
    return {
        'data': data,
        'eda_results': eda_results,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'preprocessor': preprocessor,
        'trainer': trainer,
        'best_base_model_name': best_model_name,
        'best_base_model': best_model,
        'comparison_df': comparison_df,
        'tuner': tuner,
        'final_model': tuner.best_model,
        'final_predictions': tuned_results['predictions'],
        'tuned_results': tuned_results,
        'prediction_comparison': prediction_comparison
    }


if __name__ == "__main__":
    # Run complete pipeline
    pipeline_results = main()
    
    print(" All results are stored in 'pipeline_results' dictionary")
    print("\n Quick Access:")
    print("  - pipeline_results['final_model'] - Trained model")
    print("  - pipeline_results['preprocessor'] - Data preprocessor")
    print("  - pipeline_results['feature_names'] - Feature names")
    print("  - pipeline_results['tuned_results'] - Final metrics")
    print("  - pipeline_results['comparison_df'] - Model comparison")