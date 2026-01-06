
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from utils import print_header

def calculate_metrics(y_true, y_pred):
    """
    Calculate basic performance metrics.
    """
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Calculate metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    }
    
    return metrics

def plot_confusion_matrix(y_true, y_pred, model_name):
    """
    Plot confusion matrix.
    """
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create plot
    plt.figure(figsize=(8, 6))
    
    # Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Not Churn', 'Churn'],
               yticklabels=['Not Churn', 'Churn'])
    
    # Labels
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    plt.tight_layout()
    plt.show()
    
    # Print interpretation
    tn, fp, fn, tp = cm.ravel()
    print(f"\nInterpretation:")
    print(f"  Correct predictions: {tp + tn} ({accuracy:.1%})")
    print(f"  Churners caught: {tp} out of {tp + fn} ({recall:.1%})")
    print(f"  False alarms: {fp}")
    print(f"  Missed churners: {fn}")
    
    return cm

def plot_roc_curve(y_true, y_pred_proba, model_name):
    """
    Plot ROC curve.
    """
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    # Create plot
    plt.figure(figsize=(8, 6))
    
    # ROC curve
    plt.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    
    # Diagonal (random guessing)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
            label='Random guessing')
    
    # Labels
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print AUC interpretation
    print(f"\nAUC Interpretation:")
    if roc_auc >= 0.9:
        print(f"  ✓ EXCELLENT (AUC = {roc_auc:.3f})")
    elif roc_auc >= 0.8:
        print(f"  ✓ GOOD (AUC = {roc_auc:.3f})")
    elif roc_auc >= 0.7:
        print(f"  ✓ FAIR (AUC = {roc_auc:.3f})")
    else:
        print(f"  ⚠ NEEDS IMPROVEMENT (AUC = {roc_auc:.3f})")
    
    return roc_auc

def evaluate_single_model(model, X_test, y_test, model_name):
    """
    Complete evaluation for a single model.
    """
    print_header(f"EVALUATING: {model_name}")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred_proba = None
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred)
    
    # Print metrics
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.3f}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall:    {metrics['recall']:.3f}")
    print(f"  F1 Score:  {metrics['f1']:.3f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, model_name)
    
    # Plot ROC curve if probabilities available
    roc_auc = None
    if y_pred_proba is not None:
        roc_auc = plot_roc_curve(y_test, y_pred_proba, model_name)
        metrics['roc_auc'] = roc_auc
    
    # Business recommendation
    print("\n" + "-" * 40)
    print("BUSINESS RECOMMENDATION")
    print("-" * 40)
    
    if metrics['recall'] > 0.7:
        print("✓ Good for identifying churners")
        print("  Use for retention campaigns")
    elif metrics['precision'] > 0.7:
        print("✓ Good for targeted offers")
        print("  Use for high-value customers")
    else:
        print("⚠ Model needs improvement")
        print("  Consider collecting better features")
    
    return {
        'model_name': model_name,
        'metrics': metrics,
        'roc_auc': roc_auc
    }

def compare_models(results_list):
    """
    Compare multiple models.
    """
    print_header("MODEL COMPARISON")
    
    # Create comparison table
    comparison_data = []
    
    for result in results_list:
        metrics = result['metrics']
        
        comparison_data.append({
            'Model': result['model_name'],
            'Accuracy': f"{metrics['accuracy']:.3f}",
            'Precision': f"{metrics['precision']:.3f}",
            'Recall': f"{metrics['recall']:.3f}",
            'F1 Score': f"{metrics['f1']:.3f}",
            'ROC AUC': f"{metrics.get('roc_auc', 'N/A')}"
        })
    
    # Display table
    df_comparison = pd.DataFrame(comparison_data)
    print("\n" + df_comparison.to_string(index=False))
    
    # Find best model by F1 score
    best_model = max(results_list, key=lambda x: x['metrics']['f1'])
    print(f"\n★ BEST MODEL: {best_model['model_name']}")
    print(f"  F1 Score: {best_model['metrics']['f1']:.3f}")
    
    return best_model

def run_evaluation(rf_model, xgb_model, X_test, y_test):
    """
    Run complete evaluation pipeline.
    """
    print_header("MODEL EVALUATION")
    
    # Evaluate Random Forest
    rf_results = evaluate_single_model(rf_model, X_test, y_test, "Random Forest")
    
    # Evaluate XGBoost
    xgb_results = evaluate_single_model(xgb_model, X_test, y_test, "XGBoost")
    
    # Compare models
    all_results = [rf_results, xgb_results]
    best_model = compare_models(all_results)
    
    print_header("EVALUATION COMPLETE")
    
    return best_model

if __name__ == "__main__":
    print("This module evaluates models.")
    print("Run churn_model.py to use the complete pipeline.")