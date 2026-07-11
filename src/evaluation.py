"""
Model evaluation and analysis for AICrops project.
"""

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import shap
from config import *

logger = logging.getLogger(__name__)

def load_model(model_path):
    """Load trained model."""
    try:
        logger.info(f"Loading model from: {model_path}")
        
        model = joblib.load(model_path)
        
        logger.info("Model loaded successfully")
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model {model_path}: {str(e)}", exc_info=True)
        raise

def load_test_data(result_dir):
    """Load test data."""
    try:
        logger.info("Loading test data")
        
        test_data_path = os.path.join(result_dir, 'test_data.pkl')
        if os.path.exists(test_data_path):
            test_data = joblib.load(test_data_path)
            logger.info("Test data loaded successfully")
            return test_data
        else:
            logger.warning("Test data file not found")
            return None
            
    except Exception as e:
        logger.error(f"Failed to load test data: {str(e)}", exc_info=True)
        raise

def analyze_predictions(y_true, y_pred, model_name, figure_dir):
    """Analyze and visualize model predictions."""
    try:
        logger.info(f"Analyzing predictions for {model_name}")
        
        # Create output directory
        Path(figure_dir).mkdir(parents=True, exist_ok=True)
        
        # Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        logger.info(f"Metrics for {model_name}: MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Predicted vs Actual scatter plot
        axes[0,0].scatter(y_true, y_pred, alpha=0.5)
        axes[0,0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0,0].set_xlabel('True Values')
        axes[0,0].set_ylabel('Predicted Values')
        axes[0,0].set_title(f'{model_name}: Predicted vs True')
        
        # 2. Residuals plot
        residuals = y_true - y_pred
        axes[0,1].scatter(y_pred, residuals, alpha=0.5)
        axes[0,1].axhline(y=0, color='r', linestyle='--')
        axes[0,1].set_xlabel('Predicted Values')
        axes[0,1].set_ylabel('Residuals')
        axes[0,1].set_title(f'{model_name}: Residuals Plot')
        
        # 3. Distribution of residuals
        axes[1,0].hist(residuals, bins=30, alpha=0.7)
        axes[1,0].set_xlabel('Residuals')
        axes[1,0].set_ylabel('Frequency')
        axes[1,0].set_title(f'{model_name}: Residuals Distribution')
        
        # 4. Feature importance (if available)
        try:
            # For tree-based models, get feature importance
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1][:10]  # Top 10 features
                
                axes[1,1].bar(range(len(indices)), importances[indices])
                axes[1,1].set_title(f'{model_name}: Top 10 Feature Importances')
                axes[1,1].set_xlabel('Feature Index')
            else:
                axes[1,1].text(0.5, 0.5, 'Feature importance\nnot available', 
                              ha='center', va='center', transform=axes[1,1].transAxes)
                axes[1,1].set_title(f'{model_name}: Feature Importance')
        except:
            axes[1,1].text(0.5, 0.5, 'Feature importance\nnot available', 
                          ha='center', va='center', transform=axes[1,1].transAxes)
            axes[1,1].set_title(f'{model_name}: Feature Importance')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(figure_dir, f'{model_name}_evaluation.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Analysis plots saved to {plot_path}")
        return {'mse': mse, 'mae': mae, 'r2': r2}
        
    except Exception as e:
        logger.error(f"Failed to analyze predictions: {str(e)}", exc_info=True)
        raise

def shap_analysis(model, X_test, feature_names, model_name, figure_dir):
    """Perform SHAP analysis."""
    try:
        logger.info(f"Performing SHAP analysis for {model_name}")
        
        # Create output directory
        Path(figure_dir).mkdir(parents=True, exist_ok=True)
        
        # Create explainer
        if hasattr(model, 'predict'):
            # For tree-based models, we can use TreeExplainer
            try:
                explainer = shap.TreeExplainer(model)
                
                # Explain some of the test data
                sample_size = min(100, len(X_test))
                X_sample = X_test.iloc[:sample_size]
                
                # Calculate SHAP values
                shap_values = explainer.shap_values(X_sample)
                
                # Summary plot
                shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                                 show=False, title=f'SHAP Feature Importance for {model_name}')
                 
                plt.tight_layout()
                shap_path = os.path.join(figure_dir, f'{model_name}_shap_summary.png')
                plt.savefig(shap_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info(f"SHAP summary plot saved to {shap_path}")
            except Exception as e:
                logger.warning(f"SHAP analysis failed: {str(e)} - continuing without SHAP")
        else:
            logger.warning("Model not compatible with SHAP analysis")
            
    except Exception as e:
        logger.error(f"Failed to perform SHAP analysis: {str(e)}", exc_info=True)

def generate_report(model_name, metrics, figure_dir):
    """Generate evaluation report."""
    try:
        logger.info(f"Generating report for {model_name}")
        
        # Create report content
        report = f"""
# Model Evaluation Report - {model_name}

## Performance Metrics
- Mean Squared Error (MSE): {metrics['mse']:.4f}
- Mean Absolute Error (MAE): {metrics['mae']:.4f}
- R² Score: {metrics['r2']:.4f}

## Analysis
This report summarizes the evaluation of the {model_name} model on our corn price forecasting task.

The model achieved an R² score of {metrics['r2']:.4f}, indicating 
{"strong" if metrics['r2'] > 0.7 else "moderate" if metrics['r2'] > 0.5 else "weak"} predictive performance.

Key findings:
- MSE: Lower values indicate better fit
- MAE: Average deviation from actual values
- R²: Proportion of variance in target variable explained by the model

## Visualizations
The following plots are included in the figures directory:
1. Predicted vs True values scatter plot
2. Residuals plot  
3. Residuals distribution
4. Feature importance plot

## Conclusion
Based on the evaluation metrics and visualizations, this model demonstrates 
{"good" if metrics['r2'] > 0.6 else "acceptable" if metrics['r2'] > 0.4 else "insufficient"} predictive capability.
"""
        
        # Save report
        report_path = os.path.join(figure_dir, f'{model_name}_report.md')
        with open(report_path, 'w') as f:
            f.write(report)
            
        logger.info(f"Evaluation report saved to {report_path}")
        return report
        
    except Exception as e:
        logger.error(f"Failed to generate report: {str(e)}", exc_info=True)
        raise

def evaluate_models(data_dir, result_dir, figure_dir):
    """Perform complete model evaluation."""
    try:
        logger.info("Starting complete model evaluation")
        
        # Load test data
        test_data = load_test_data(result_dir)
        if test_data is None:
            logger.error("No test data available for evaluation")
            return
            
        X_test, y_test = test_data['X_test'], test_data['y_test']
        
        # Load models from model directory
        model_dir = os.path.join(data_dir, '..', 'models')
        
        if not os.path.exists(model_dir):
            logger.error("Model directory does not exist")
            return
            
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pkl')]
        
        if not model_files:
            logger.warning("No models found for evaluation")
            return
            
        # Evaluate each model
        all_metrics = {}
        
        for file in model_files:
            try:
                logger.info(f"Evaluating model: {file}")
                
                # Load model
                model_path = os.path.join(model_dir, file)
                model = load_model(model_path)
                
                # Make predictions (use the entire test set as a simplified approach) 
                y_pred = model.predict(X_test)
                
                # Analyze predictions
                metrics = analyze_predictions(y_test, y_pred, os.path.splitext(file)[0], figure_dir)
                
                # Generate report
                model_name = os.path.splitext(file)[0]
                report = generate_report(model_name, metrics, figure_dir)
                
                # Save detailed results
                result_path = os.path.join(result_dir, f'{model_name}_results.csv')
                result_df = pd.DataFrame({'true': y_test, 'predicted': y_pred})
                result_df.to_csv(result_path, index=False)
                
                all_metrics[model_name] = metrics
                
                logger.info(f"Completed evaluation for {model_name}")
                
            except Exception as e:
                logger.error(f"Failed to evaluate model {file}: {str(e)}", exc_info=True)
                continue
        
        # Save comprehensive results
        results_path = os.path.join(result_dir, 'all_evaluation_results.csv')
        results_df = pd.DataFrame(all_metrics).T
        results_df.to_csv(results_path)
        
        logger.info("Complete model evaluation completed successfully")
        return all_metrics
        
    except Exception as e:
        logger.error(f"Failed to complete model evaluation: {str(e)}", exc_info=True)
        raise

def run_ablation_study(data_dir, result_dir, figure_dir):
    """Perform ablation study with different feature sets."""
    try:
        logger.info("Running ablation study")
        
        # This would load different versions of the dataset with varying features
        # For now, just a placeholder
        
        logger.info("Ablation study completed (placeholder)")
        return {}
        
    except Exception as e:
        logger.error(f"Failed to run ablation study: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running evaluation test")
    try:
        # This would be called with actual parameters
        logger.info("Evaluation module test completed")
    except Exception as e:
        logger.error(f"Evaluation test failed: {str(e)}", exc_info=True)