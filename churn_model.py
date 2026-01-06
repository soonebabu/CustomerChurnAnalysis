import sys
import config
from utils import print_header

def main():
    """Main function - runs the complete pipeline."""
    print_header("CUSTOMER CHURN PREDICTION SYSTEM")
    print("\nThis will:")
    print("1. Prepare your customer data")
    print("2. Train Random Forest and XGBoost models")
    print("3. Evaluate both models")
    print("4. Save the best model")
    print("\n" + "-" * 60)
    
    # Ask for confirmation
    response = input("\nReady to run? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    try:
        # Step 1: Data Preparation
        print_header("STEP 1: DATA PREPARATION")
        
        from data_prep import run_data_preparation
        X, y, cust_ids = run_data_preparation()
        
        if X is None:
            print("  Data preparation failed. Exiting.")
            return
        
        # Step 2: Model Training
        print_header("STEP 2: MODEL TRAINING")
        
        from train_models import run_model_training
        training_results = run_model_training(X, y)
        
        if training_results is None:
            print("  Model training failed. Exiting.")
            return
        
        # Step 3: Model Evaluation
        print_header("STEP 3: MODEL EVALUATION")
        
        from evaluate_models import run_evaluation
        best_model_info = run_evaluation(
            training_results['rf_model'],
            training_results['xgb_model'],
            training_results['X_test'],
            training_results['y_test']
        )
        
        # Step 4: Save Best Model
        print_header("STEP 4: SAVING BEST MODEL")
        
        from train_models import save_model
        
        # Decide which model is better
        if best_model_info['model_name'] == "Random Forest":
            best_model = training_results['rf_model']
            model_name = "best_random_forest"
        else:
            best_model = training_results['xgb_model']
            model_name = "best_xgboost"
        
        # Get feature names
        feature_names = list(X.columns) if hasattr(X, 'columns') else None
        
        # Save best model
        save_model(best_model, model_name, feature_names)
        
        print_header("ALL DONE!")
        print("\nNext steps:")
        print("1. Use the saved model to predict churn for new customers")
        print("2. Check the confusion matrix to understand model errors")
        print("3. Retrain the model monthly with new data")
        
        print("\nTo make predictions:")
        print("""
        from train_models import load_model
        import pandas as pd
        
        # Load the model
        model_data = load_model('saved_models/best_model_rf_or_Xgboost.pkl')
        model = model_data['model']
        
        # Load new data
        new_data = pd.read_csv('new_customers.csv')
        
        # Prepare data (same steps as training)
        # ... your data prep code ...
        
        # Make predictions
        predictions = model.predict(prepared_data)
        
        # Get probabilities
        probabilities = model.predict_proba(prepared_data)[:, 1]
        """)
        
    except Exception as e:
        print(f"\n  ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure customer_data.csv exists")
        print("2. Check file permissions")
        print("3. Ensure CSV has required columns")

if __name__ == "__main__":
    main()