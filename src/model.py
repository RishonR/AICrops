"""
Machine learning models for AICrops project.
"""

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from config import *
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
import lightgbm as lgb
import catboost as cat

logger = logging.getLogger(__name__)

def load_dataset(data_dir):
    """Load the merged dataset."""
    try:
        logger.info("Loading master dataset")
        
        dataset_path = os.path.join(data_dir, 'master_dataset.csv')
        if os.path.exists(dataset_path):
            data = pd.read_csv(dataset_path)
            logger.info(f"Dataset loaded successfully with {len(data)} rows and {len(data.columns)} columns")
            return data
        else:
            logger.error("Dataset file not found")
            return None
            
    except Exception as e:
        logger.error(f"Failed to load dataset: {str(e)}", exc_info=True)
        raise

def prepare_features(data):
    """Prepare features for training."""
    try:
        logger.info("Preparing features")
        
        if data is None or data.empty:
            logger.warning("No data to prepare features")
            return None, None
            
        # Extract embedding features
        if 'embedding' in data.columns:
            # Convert embeddings from array-like strings back to arrays
            embedding_features = []
            for emb_str in data['embedding']:
                if isinstance(emb_str, str):
                    # Convert string representation of array back to numpy array
                    try:
                        emb_array = np.fromstring(emb_str.strip('[]'), sep=' ')
                        embedding_features.append(emb_array)
                    except:
                        # Skip malformed entries
                        logger.warning("Skipping malformed embedding")
                        continue
                else:
                    embedding_features.append(emb_str)
                    
            # Create DataFrame with individual features
            if len(embedding_features) > 0:
                embedding_df = pd.DataFrame(embedding_features)
                # Add prefix to avoid column name conflicts
                embedding_df.columns = [f'embedding_{i}' for i in range(len(embedding_df.columns))]
                
                # Combine with other features (excluding the embedding column)
                feature_columns = [col for col in data.columns if col != 'embedding']
                remaining_data = data[feature_columns]
                
                # Concatenate 
                final_features = pd.concat([remaining_data, embedding_df], axis=1)
            else:
                logger.warning("No valid embeddings found - using only other features")
                final_features = data.drop(['embedding'], axis=1, errors='ignore')
        else:
            # No embeddings in dataset
            final_features = data
            
        # Identify target variable (assuming there's a 'Forward_Return_30d' column or similar)
        target_columns = [col for col in final_features.columns if 'return' in col.lower() or 'target' in col.lower()]
        
        if not target_columns:
            # If no return columns found, use the last numeric column as target
            numeric_cols = final_features.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_col = numeric_cols[-1]
                logger.info(f"No explicit target column found, using {target_col} as target")
                target_columns = [target_col] 
            
        # Separate features and targets
        if target_columns:
            y = final_features[target_columns[0]]  # Use first return column as target
            X = final_features.drop(target_columns, axis=1)
        else:
            logger.warning("No target variable found in dataset")
            # Use all numeric columns except index-like columns as features
            X = final_features.select_dtypes(include=[np.number])
            y = None
            
        logger.info(f"Feature preparation completed. Features: {X.shape}, Target: {y.shape}") 
        return X, y
        
    except Exception as e:
        logger.error(f"Failed to prepare features: {str(e)}", exc_info=True)
        raise

def split_data(X, y, test_size=0.2, random_state=RANDOM_SEED):
    """Split data into train/test sets."""
    try:
        logger.info("Splitting data")
        
        if X is None or y is None:
            logger.warning("No data to split")
            return None, None, None, None
            
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=False
        )
        
        logger.info(f"Data split completed. Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test
        
    except Exception as e:
        logger.error(f"Failed to split data: {str(e)}", exc_info=True)
        raise

def create_models():
    """Create baseline models."""
    try:
        logger.info("Creating baseline models")
        
        models = {
            'linear_regression': LinearRegression(),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED),
            'xgboost': XGBRegressor(n_estimators=100, random_state=RANDOM_SEED),
            'lightgbm': lgb.LGBMRegressor(n_estimators=100, random_state=RANDOM_SEED)
        }
        
        logger.info("Baseline models created successfully")
        return models
        
    except Exception as e:
        logger.error(f"Failed to create models: {str(e)}", exc_info=True)
        raise

def train_model(model, X_train, y_train):
    """Train a single model."""
    try:
        logger.info(f"Training model: {type(model).__name__}")
        
        # Train the model
        model.fit(X_train, y_train)
        
        logger.info(f"Model {type(model).__name__} trained successfully")
        return model
        
    except Exception as e:
        logger.error(f"Failed to train model {type(model).__name__}: {str(e)}", exc_info=True)
        raise

def train_models(data_dir, model_dir, result_dir):
    """Train all models."""
    try:
        logger.info("Starting model training")
        
        # Load dataset
        data = load_dataset(data_dir)
        
        if data is None or data.empty:
            logger.error("No data to train models")
            return
            
        # Prepare features  
        X, y = prepare_features(data)
        
        if X is None or y is None:
            logger.error("No features/targets available for training")
            return
            
        # Split data
        X_train, X_test, y_train, y_test = split_data(X, y)
        
        if X_train is None:
            logger.error("Training data not available")
            return
            
        # Create models
        models = create_models()
        
        # Train each model and save
        trained_models = {}
        
        for name, model in models.items():
            logger.info(f"Training {name}")
            
            try:
                trained_model = train_model(model, X_train, y_train)
                
                # Save model
                model_path = os.path.join(model_dir, f'{name}_model.pkl')
                joblib.dump(trained_model, model_path)
                logger.info(f"Model saved to {model_path}")
                
                # Store for evaluation
                trained_models[name] = trained_model
                
            except Exception as e:
                logger.error(f"Failed to train {name}: {str(e)}", exc_info=True)
                continue
        
        # Save test data for later evaluation
        test_data = {
            'X_test': X_test,
            'y_test': y_test
        }
        
        joblib.dump(test_data, os.path.join(result_dir, 'test_data.pkl'))
        logger.info("Test data saved")
        
        logger.info("Model training completed successfully")
        return trained_models
        
    except Exception as e:
        logger.error(f"Failed to train models: {str(e)}", exc_info=True)
        raise

def evaluate_models(data_dir, result_dir, figure_dir):
    """Evaluate all trained models."""
    try:
        logger.info("Starting model evaluation")
        
        # Load test data
        test_data_path = os.path.join(result_dir, 'test_data.pkl')
        if os.path.exists(test_data_path):
            test_data = joblib.load(test_data_path)
            X_test, y_test = test_data['X_test'], test_data['y_test']
        else:
            logger.warning("No test data found")
            return
            
        # Load models
        model_dir = os.path.join(data_dir, '..', 'models')
        
        if not os.path.exists(model_dir):
            logger.error("Model directory does not exist")
            return
            
        # Find all saved models
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pkl')]
        
        if not model_files:
            logger.warning("No models found for evaluation")
            return
            
        metrics = {}
        
        for file in model_files:
            try:
                logger.info(f"Evaluating model: {file}")
                
                # Load model
                model_path = os.path.join(model_dir, file)
                model = joblib.load(model_path)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Store results
                model_name = os.path.splitext(file)[0]
                metrics[model_name] = {
                    'mse': mse,
                    'mae': mae,
                    'r2': r2,
                    'predictions': y_pred
                }
                
                logger.info(f"Evaluation completed for {model_name}: MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
                
            except Exception as e:
                logger.error(f"Failed to evaluate model {file}: {str(e)}", exc_info=True)
                continue
        
        # Save evaluation results
        results_path = os.path.join(result_dir, 'model_evaluation.csv')
        metrics_df = pd.DataFrame(metrics).T
        metrics_df.to_csv(results_path)
        
        logger.info("Model evaluation completed successfully")
        return metrics
        
    except Exception as e:
        logger.error(f"Failed to evaluate models: {str(e)}", exc_info=True)
        raise

def hyperparameter_search(X_train, y_train, model_type='xgboost'):
    """Perform hyperparameter search for a specific model."""
    try:
        logger.info(f"Starting hyperparameter search for {model_type}")
        
        # This is a basic example - in reality this would use GridSearch or similar
        if model_type == 'xgboost':
            model = XGBRegressor()
            # In practice, you'd do:
            # param_grid = {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]}
            # grid_search = GridSearchCV(model, param_grid, cv=3)
            # best_model = grid_search.fit(X_train, y_train)
            logger.info("Hyperparameter search completed (placeholder)")
        else:
            logger.warning(f"Hyperparameter search not implemented for {model_type}")
            
    except Exception as e:
        logger.error(f"Failed to perform hyperparameter search: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running model test")
    try:
        # This would be called with actual parameters
        logger.info("Model module test completed")
    except Exception as e:
        logger.error(f"Model test failed: {str(e)}", exc_info=True)