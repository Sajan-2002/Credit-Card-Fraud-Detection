"""
Fraud prediction service for Credit Card Fraud Detection System
"""
import numpy as np
import pandas as pd
import time
from datetime import datetime
from typing import Dict, List, Any, Optional, Union
import logging

from .model_persistence import ModelPersistence
from .exceptions import PredictionError, ValidationError
from config import PREDICTION_PARAMS, MODEL_FILE, PREPROCESSOR_FILE


class FraudPredictor:
    """
    Real-time fraud prediction service
    """
    
    def __init__(self, model_path: Optional[str] = None, 
                 preprocessor_path: Optional[str] = None):
        """
        Initialize fraud predictor with model and preprocessor
        
        Args:
            model_path: Optional path to saved model
            preprocessor_path: Optional path to saved preprocessor
        """
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.preprocessor = None
        self.model_metadata = {}
        self.is_ready = False
        
        # Load model and preprocessor
        self._load_model_and_preprocessor(model_path, preprocessor_path)
    
    def _load_model_and_preprocessor(self, model_path: Optional[str] = None,
                                   preprocessor_path: Optional[str] = None) -> None:
        """
        Load model and preprocessor from disk
        
        Args:
            model_path: Optional path to model file
            preprocessor_path: Optional path to preprocessor file
        """
        try:
            persistence = ModelPersistence()
            
            # Try to load model with preprocessor first
            try:
                model_package = persistence.load_model_with_preprocessor(model_path)
                self.model = model_package['model']
                self.model_metadata = model_package['metadata']
                
                if 'preprocessor' in model_package:
                    self.preprocessor = model_package['preprocessor']
                    self.logger.info("Loaded model with integrated preprocessor")
                else:
                    self.logger.info("Loaded model without preprocessor")
                
            except Exception as e:
                self.logger.warning(f"Failed to load integrated model: {str(e)}")
                
                # Fallback: try to load model and preprocessor separately
                model_package = persistence.load_model(model_path)
                self.model = model_package['model']
                self.model_metadata = model_package['metadata']
                
                # Try to load preprocessor separately if path provided
                if preprocessor_path or PREPROCESSOR_FILE.exists():
                    try:
                        from .data_preprocessor import DataPreprocessor
                        self.preprocessor = DataPreprocessor()
                        self.preprocessor.load_preprocessor(preprocessor_path)
                        self.logger.info("Loaded model and preprocessor separately")
                    except Exception as prep_e:
                        self.logger.warning(f"Failed to load preprocessor: {str(prep_e)}")
                        self.preprocessor = None
            
            # Validate loaded model
            validation_results = persistence.validate_loaded_model(self.model)
            if not validation_results['is_valid']:
                raise PredictionError(f"Model validation failed: {validation_results['checks_failed']}")
            
            self.is_ready = True
            self.logger.info("Fraud predictor initialized successfully")
            
        except Exception as e:
            error_msg = f"Failed to initialize fraud predictor: {str(e)}"
            self.logger.error(error_msg)
            raise PredictionError(error_msg) from e
    
    def predict_fraud(self, transaction_features: Union[Dict[str, float], pd.DataFrame]) -> Dict[str, Any]:
        """
        Predict fraud for a single transaction
        
        Args:
            transaction_features: Transaction features as dict or DataFrame
            
        Returns:
            Dict: Prediction result with fraud probability and classification
        """
        try:
            if not self.is_ready:
                raise PredictionError("Predictor not ready. Model not loaded.")
            
            start_time = time.time()
            
            # Convert input to DataFrame if needed
            if isinstance(transaction_features, dict):
                df = pd.DataFrame([transaction_features])
            elif isinstance(transaction_features, pd.DataFrame):
                df = transaction_features.copy()
            else:
                raise PredictionError("Invalid input format. Expected dict or DataFrame.")
            
            # Validate input features
            self._validate_input_features(df)
            
            # Reorder columns to match expected order and remove extra columns
            if self.preprocessor and hasattr(self.preprocessor, 'feature_columns'):
                expected_features = self.preprocessor.feature_columns
                # Keep only expected features in the correct order
                df = df[expected_features]
            
            # Preprocess if preprocessor is available
            if self.preprocessor:
                X = self.preprocessor.transform(df)
            else:
                X = df.values
            
            # Make prediction
            fraud_probability = float(self.model.predict_proba(X)[0, 1])
            is_fraud = fraud_probability >= PREDICTION_PARAMS['default_threshold']
            
            # Calculate processing time
            processing_time_ms = (time.time() - start_time) * 1000
            
            # Check if processing time meets requirement
            if processing_time_ms > PREDICTION_PARAMS['max_prediction_time_ms']:
                self.logger.warning(f"Prediction took {processing_time_ms:.2f}ms (max: {PREDICTION_PARAMS['max_prediction_time_ms']}ms)")
            
            # Create result
            result = {
                'transaction_id': transaction_features.get('transaction_id', f"txn_{int(time.time())}"),
                'fraud_probability': fraud_probability,
                'is_fraud': is_fraud,
                'confidence_score': max(fraud_probability, 1 - fraud_probability),
                'threshold_used': PREDICTION_PARAMS['default_threshold'],
                'processing_time_ms': processing_time_ms,
                'timestamp': datetime.now().isoformat(),
                'model_version': self.model_metadata.get('version', 'unknown')
            }
            
            return result
            
        except Exception as e:
            error_msg = f"Fraud prediction failed: {str(e)}"
            self.logger.error(error_msg)
            raise PredictionError(error_msg) from e
    
    def predict_batch(self, transactions: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Predict fraud for multiple transactions
        
        Args:
            transactions: DataFrame containing multiple transactions
            
        Returns:
            List: List of prediction results
        """
        try:
            if not self.is_ready:
                raise PredictionError("Predictor not ready. Model not loaded.")
            
            self.logger.info(f"Processing batch of {len(transactions)} transactions")
            
            start_time = time.time()
            
            # Validate input
            if transactions.empty:
                return []
            
            # Process in batches if too large
            batch_size = PREDICTION_PARAMS['batch_size']
            results = []
            
            for i in range(0, len(transactions), batch_size):
                batch = transactions.iloc[i:i + batch_size]
                
                # Validate batch features
                self._validate_input_features(batch)
                
                # Reorder columns to match expected order and remove extra columns
                if self.preprocessor and hasattr(self.preprocessor, 'feature_columns'):
                    expected_features = self.preprocessor.feature_columns
                    # Keep only expected features in the correct order
                    batch = batch[expected_features]
                
                # Preprocess if preprocessor available
                if self.preprocessor:
                    X_batch = self.preprocessor.transform(batch)
                else:
                    X_batch = batch.values
                
                # Make predictions
                probabilities = self.model.predict_proba(X_batch)[:, 1]
                predictions = probabilities >= PREDICTION_PARAMS['default_threshold']
                
                # Create results for this batch
                for j, (prob, pred) in enumerate(zip(probabilities, predictions)):
                    row_idx = i + j
                    result = {
                        'transaction_id': batch.iloc[j].get('transaction_id', f"txn_{row_idx}"),
                        'fraud_probability': float(prob),
                        'is_fraud': bool(pred),
                        'confidence_score': max(prob, 1 - prob),
                        'threshold_used': PREDICTION_PARAMS['default_threshold'],
                        'batch_index': row_idx,
                        'timestamp': datetime.now().isoformat(),
                        'model_version': self.model_metadata.get('version', 'unknown')
                    }
                    results.append(result)
            
            # Calculate total processing time
            total_time_ms = (time.time() - start_time) * 1000
            avg_time_per_transaction = total_time_ms / len(transactions)
            
            self.logger.info(f"Batch processing completed in {total_time_ms:.2f}ms "
                           f"({avg_time_per_transaction:.2f}ms per transaction)")
            
            return results
            
        except Exception as e:
            error_msg = f"Batch prediction failed: {str(e)}"
            self.logger.error(error_msg)
            raise PredictionError(error_msg) from e
    
    def get_fraud_probability(self, transaction_features: Union[Dict[str, float], pd.DataFrame]) -> float:
        """
        Get fraud probability for a transaction (simplified interface)
        
        Args:
            transaction_features: Transaction features
            
        Returns:
            float: Fraud probability (0-1)
        """
        try:
            result = self.predict_fraud(transaction_features)
            return result['fraud_probability']
            
        except Exception as e:
            error_msg = f"Failed to get fraud probability: {str(e)}"
            self.logger.error(error_msg)
            raise PredictionError(error_msg) from e
    
    def predict_with_custom_threshold(self, transaction_features: Union[Dict[str, float], pd.DataFrame],
                                    threshold: float) -> Dict[str, Any]:
        """
        Predict fraud with custom threshold
        
        Args:
            transaction_features: Transaction features
            threshold: Custom classification threshold
            
        Returns:
            Dict: Prediction result with custom threshold
        """
        try:
            if not 0 <= threshold <= 1:
                raise ValidationError("Threshold must be between 0 and 1")
            
            # Get base prediction
            result = self.predict_fraud(transaction_features)
            
            # Apply custom threshold
            result['is_fraud'] = result['fraud_probability'] >= threshold
            result['threshold_used'] = threshold
            result['confidence_score'] = max(result['fraud_probability'], 1 - result['fraud_probability'])
            
            return result
            
        except Exception as e:
            error_msg = f"Custom threshold prediction failed: {str(e)}"
            self.logger.error(error_msg)
            raise PredictionError(error_msg) from e
    
    def _validate_input_features(self, df: pd.DataFrame) -> None:
        """
        Validate input features match expected format
        
        Args:
            df: Input DataFrame to validate
        """
        try:
            # Check if DataFrame is empty
            if df.empty:
                raise ValidationError("Input DataFrame is empty")
            
            # If preprocessor is available, use its feature validation
            if self.preprocessor and hasattr(self.preprocessor, 'feature_columns'):
                expected_features = self.preprocessor.feature_columns
                if expected_features:
                    missing_features = set(expected_features) - set(df.columns)
                    if missing_features:
                        raise ValidationError(f"Missing required features: {missing_features}")
                    
                    extra_features = set(df.columns) - set(expected_features)
                    if extra_features:
                        self.logger.warning(f"Extra features will be ignored: {extra_features}")
            
            # Check for missing values
            if df.isnull().any().any():
                raise ValidationError("Input contains missing values")
            
            # Check for infinite values
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                if np.isinf(df[numeric_cols]).any().any():
                    raise ValidationError("Input contains infinite values")
            
        except ValidationError:
            raise
        except Exception as e:
            error_msg = f"Input validation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def get_predictor_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded predictor
        
        Returns:
            Dict: Predictor information
        """
        return {
            'is_ready': self.is_ready,
            'has_model': self.model is not None,
            'has_preprocessor': self.preprocessor is not None,
            'model_metadata': self.model_metadata,
            'default_threshold': PREDICTION_PARAMS['default_threshold'],
            'max_prediction_time_ms': PREDICTION_PARAMS['max_prediction_time_ms'],
            'batch_size': PREDICTION_PARAMS['batch_size']
        }