"""
Model training functionality for Credit Card Fraud Detection System
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score
from typing import Dict, Any, Optional, Tuple
import logging
import warnings

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not available. Only Logistic Regression and Random Forest will be used.")

from .exceptions import ModelTrainingError
from config import MODEL_PARAMS, EVALUATION_PARAMS


class ModelTrainer:
    """
    Handles training of multiple machine learning models for fraud detection
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_importance = {}
        
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                    X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Train multiple ML models and compare their performance
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            Dict: Trained models and their performance metrics
        """
        try:
            self.logger.info("Starting model training with multiple algorithms")
            
            # Initialize models
            models_to_train = {
                'logistic_regression': LogisticRegression(**MODEL_PARAMS['logistic_regression']),
                'random_forest': RandomForestClassifier(**MODEL_PARAMS['random_forest'])
            }
            
            # Add XGBoost if available
            if XGBOOST_AVAILABLE:
                models_to_train['xgboost'] = xgb.XGBClassifier(**MODEL_PARAMS['xgboost'])
            
            model_results = {}
            
            # Train each model
            for name, model in models_to_train.items():
                self.logger.info(f"Training {name}...")
                
                try:
                    # Train the model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_val)
                    y_pred_proba = model.predict_proba(X_val)[:, 1]
                    
                    # Calculate metrics
                    auc_score = roc_auc_score(y_val, y_pred_proba)
                    
                    # Cross-validation score
                    cv_scores = cross_val_score(
                        model, X_train, y_train, 
                        cv=EVALUATION_PARAMS['cv_folds'], 
                        scoring='roc_auc'
                    )
                    
                    # Store results
                    model_results[name] = {
                        'model': model,
                        'auc_score': auc_score,
                        'cv_mean': cv_scores.mean(),
                        'cv_std': cv_scores.std(),
                        'predictions': y_pred,
                        'probabilities': y_pred_proba
                    }
                    
                    # Store feature importance if available
                    if hasattr(model, 'feature_importances_'):
                        self.feature_importance[name] = model.feature_importances_
                    elif hasattr(model, 'coef_'):
                        self.feature_importance[name] = np.abs(model.coef_[0])
                    
                    self.logger.info(f"{name} - AUC: {auc_score:.4f}, CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to train {name}: {str(e)}")
                    continue
            
            if not model_results:
                raise ModelTrainingError("No models were successfully trained")
            
            self.models = model_results
            self.logger.info(f"Successfully trained {len(model_results)} models")
            
            return model_results
            
        except Exception as e:
            error_msg = f"Model training failed: {str(e)}"
            self.logger.error(error_msg)
            raise ModelTrainingError(error_msg) from e
    
    def select_best_model(self, models: Optional[Dict] = None, 
                         X_val: Optional[np.ndarray] = None, 
                         y_val: Optional[np.ndarray] = None) -> Any:
        """
        Select the best performing model based on validation metrics
        
        Args:
            models: Optional dictionary of models. If None, uses self.models
            X_val: Validation features (not used in current implementation)
            y_val: Validation labels (not used in current implementation)
            
        Returns:
            Best performing model
        """
        try:
            models_to_evaluate = models or self.models
            
            if not models_to_evaluate:
                raise ModelTrainingError("No models available for selection")
            
            # Find best model based on AUC score
            best_score = 0
            best_name = None
            
            for name, results in models_to_evaluate.items():
                auc_score = results['auc_score']
                
                # Check if model meets minimum AUC requirement
                if auc_score >= EVALUATION_PARAMS['min_auc_score']:
                    if auc_score > best_score:
                        best_score = auc_score
                        best_name = name
            
            if best_name is None:
                # If no model meets minimum requirement, select the best available
                best_name = max(models_to_evaluate.keys(), 
                              key=lambda x: models_to_evaluate[x]['auc_score'])
                best_score = models_to_evaluate[best_name]['auc_score']
                
                self.logger.warning(f"No model meets minimum AUC requirement of {EVALUATION_PARAMS['min_auc_score']}")
            
            self.best_model = models_to_evaluate[best_name]['model']
            self.best_model_name = best_name
            
            self.logger.info(f"Selected best model: {best_name} with AUC score: {best_score:.4f}")
            
            return self.best_model
            
        except Exception as e:
            error_msg = f"Model selection failed: {str(e)}"
            self.logger.error(error_msg)
            raise ModelTrainingError(error_msg) from e
    
    def hyperparameter_tuning(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        """
        Perform hyperparameter tuning for a specific model
        
        Args:
            model_name: Name of the model to tune
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Best model after hyperparameter tuning
        """
        try:
            self.logger.info(f"Starting hyperparameter tuning for {model_name}")
            
            # Define parameter grids
            param_grids = {
                'logistic_regression': {
                    'C': [0.1, 1.0, 10.0, 100.0],
                    'max_iter': [1000, 2000]
                },
                'random_forest': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10]
                }
            }
            
            if XGBOOST_AVAILABLE and model_name == 'xgboost':
                param_grids['xgboost'] = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2]
                }
            
            if model_name not in param_grids:
                raise ModelTrainingError(f"Hyperparameter tuning not supported for {model_name}")
            
            # Initialize base model
            if model_name == 'logistic_regression':
                base_model = LogisticRegression(random_state=MODEL_PARAMS['logistic_regression']['random_state'])
            elif model_name == 'random_forest':
                base_model = RandomForestClassifier(random_state=MODEL_PARAMS['random_forest']['random_state'])
            elif model_name == 'xgboost' and XGBOOST_AVAILABLE:
                base_model = xgb.XGBClassifier(random_state=MODEL_PARAMS['xgboost']['random_state'])
            else:
                raise ModelTrainingError(f"Unknown model: {model_name}")
            
            # Perform grid search
            grid_search = GridSearchCV(
                base_model,
                param_grids[model_name],
                cv=EVALUATION_PARAMS['cv_folds'],
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            self.logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
            self.logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
            
            return grid_search.best_estimator_
            
        except Exception as e:
            error_msg = f"Hyperparameter tuning failed for {model_name}: {str(e)}"
            self.logger.error(error_msg)
            raise ModelTrainingError(error_msg) from e
    
    def get_feature_importance(self, model_name: Optional[str] = None) -> Dict[str, float]:
        """
        Get feature importance from trained models
        
        Args:
            model_name: Optional specific model name. If None, returns best model importance
            
        Returns:
            Dict: Feature importance scores
        """
        try:
            if model_name:
                if model_name not in self.feature_importance:
                    raise ModelTrainingError(f"Feature importance not available for {model_name}")
                importance_scores = self.feature_importance[model_name]
            else:
                if self.best_model_name and self.best_model_name in self.feature_importance:
                    importance_scores = self.feature_importance[self.best_model_name]
                else:
                    raise ModelTrainingError("No feature importance available")
            
            # Create feature importance dictionary (assuming feature names are indices for now)
            feature_importance_dict = {
                f'feature_{i}': float(score) 
                for i, score in enumerate(importance_scores)
            }
            
            # Sort by importance
            sorted_importance = dict(
                sorted(feature_importance_dict.items(), 
                      key=lambda x: x[1], reverse=True)
            )
            
            return sorted_importance
            
        except Exception as e:
            error_msg = f"Failed to get feature importance: {str(e)}"
            self.logger.error(error_msg)
            raise ModelTrainingError(error_msg) from e
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get summary of all trained models
        
        Returns:
            Dict: Summary of model performance
        """
        try:
            if not self.models:
                return {"message": "No models have been trained yet"}
            
            summary = {
                'total_models': len(self.models),
                'best_model': self.best_model_name,
                'model_performance': {}
            }
            
            for name, results in self.models.items():
                summary['model_performance'][name] = {
                    'auc_score': results['auc_score'],
                    'cv_mean': results['cv_mean'],
                    'cv_std': results['cv_std'],
                    'meets_min_auc': results['auc_score'] >= EVALUATION_PARAMS['min_auc_score']
                }
            
            return summary
            
        except Exception as e:
            error_msg = f"Failed to generate model summary: {str(e)}"
            self.logger.error(error_msg)
            raise ModelTrainingError(error_msg) from e