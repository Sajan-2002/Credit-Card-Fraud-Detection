"""
Prediction logging and audit trail for Credit Card Fraud Detection System
"""
import pandas as pd
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
import json

from .exceptions import ValidationError
from config import PREDICTIONS_LOG, LOGS_DIR


class PredictionLogger:
    """
    Handles logging of predictions for audit and monitoring purposes
    """
    
    def __init__(self, log_file_path: Optional[str] = None):
        """
        Initialize prediction logger
        
        Args:
            log_file_path: Optional custom path for prediction log file
        """
        self.logger = logging.getLogger(__name__)
        self.log_file_path = Path(log_file_path) if log_file_path else PREDICTIONS_LOG
        
        # Ensure log directory exists
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize log file with headers if it doesn't exist
        self._initialize_log_file()
    
    def _initialize_log_file(self) -> None:
        """Initialize the prediction log file with headers"""
        try:
            if not self.log_file_path.exists():
                headers = [
                    'timestamp', 'transaction_id', 'fraud_probability', 'is_fraud',
                    'confidence_score', 'threshold_used', 'processing_time_ms',
                    'model_version', 'input_features_hash', 'prediction_id'
                ]
                
                with open(self.log_file_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(headers)
                
                self.logger.info(f"Initialized prediction log file: {self.log_file_path}")
            
        except Exception as e:
            error_msg = f"Failed to initialize log file: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def log_prediction(self, prediction_result: Dict[str, Any],
                      input_features: Optional[Dict[str, Any]] = None) -> str:
        """
        Log a single prediction result
        
        Args:
            prediction_result: Result from fraud prediction
            input_features: Optional input features for audit trail
            
        Returns:
            str: Unique prediction ID
        """
        try:
            # Generate unique prediction ID
            prediction_id = self._generate_prediction_id()
            
            # Create input features hash for audit
            features_hash = self._hash_features(input_features) if input_features else None
            
            # Prepare log entry
            log_entry = {
                'timestamp': prediction_result.get('timestamp', datetime.now().isoformat()),
                'transaction_id': prediction_result.get('transaction_id', ''),
                'fraud_probability': prediction_result.get('fraud_probability', 0.0),
                'is_fraud': prediction_result.get('is_fraud', False),
                'confidence_score': prediction_result.get('confidence_score', 0.0),
                'threshold_used': prediction_result.get('threshold_used', 0.5),
                'processing_time_ms': prediction_result.get('processing_time_ms', 0.0),
                'model_version': prediction_result.get('model_version', 'unknown'),
                'input_features_hash': features_hash,
                'prediction_id': prediction_id
            }
            
            # Write to CSV log
            with open(self.log_file_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=log_entry.keys())
                writer.writerow(log_entry)
            
            # Also log detailed features if provided
            if input_features:
                self._log_detailed_features(prediction_id, input_features, prediction_result)
            
            return prediction_id
            
        except Exception as e:
            error_msg = f"Failed to log prediction: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def log_batch_predictions(self, prediction_results: List[Dict[str, Any]],
                            input_features_list: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """
        Log multiple prediction results
        
        Args:
            prediction_results: List of prediction results
            input_features_list: Optional list of input features
            
        Returns:
            List[str]: List of prediction IDs
        """
        try:
            prediction_ids = []
            
            for i, result in enumerate(prediction_results):
                input_features = input_features_list[i] if input_features_list else None
                prediction_id = self.log_prediction(result, input_features)
                prediction_ids.append(prediction_id)
            
            self.logger.info(f"Logged {len(prediction_results)} batch predictions")
            
            return prediction_ids
            
        except Exception as e:
            error_msg = f"Failed to log batch predictions: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _log_detailed_features(self, prediction_id: str, input_features: Dict[str, Any],
                             prediction_result: Dict[str, Any]) -> None:
        """
        Log detailed features to separate JSON file for audit
        
        Args:
            prediction_id: Unique prediction identifier
            input_features: Input features used for prediction
            prediction_result: Prediction result
        """
        try:
            # Create detailed log directory
            detailed_log_dir = LOGS_DIR / 'detailed_predictions'
            detailed_log_dir.mkdir(exist_ok=True)
            
            # Create detailed log entry
            detailed_entry = {
                'prediction_id': prediction_id,
                'timestamp': prediction_result.get('timestamp', datetime.now().isoformat()),
                'transaction_id': prediction_result.get('transaction_id', ''),
                'input_features': input_features,
                'prediction_result': prediction_result
            }
            
            # Save to JSON file (one file per day)
            date_str = datetime.now().strftime('%Y%m%d')
            detailed_log_file = detailed_log_dir / f'predictions_{date_str}.json'
            
            # Append to existing file or create new one
            if detailed_log_file.exists():
                with open(detailed_log_file, 'r') as f:
                    existing_data = json.load(f)
            else:
                existing_data = []
            
            existing_data.append(detailed_entry)
            
            with open(detailed_log_file, 'w') as f:
                json.dump(existing_data, f, indent=2, default=str)
            
        except Exception as e:
            self.logger.warning(f"Failed to log detailed features: {str(e)}")
    
    def get_prediction_history(self, limit: Optional[int] = 100,
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve prediction history from logs
        
        Args:
            limit: Maximum number of records to return
            start_date: Start date filter (YYYY-MM-DD format)
            end_date: End date filter (YYYY-MM-DD format)
            
        Returns:
            pd.DataFrame: Prediction history
        """
        try:
            if not self.log_file_path.exists():
                return pd.DataFrame()
            
            # Read the log file
            df = pd.read_csv(self.log_file_path, low_memory=False)
            
            if df.empty:
                return df
            
            # Convert timestamp to datetime with flexible parsing
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')
            
            # Apply date filters
            if start_date:
                start_dt = pd.to_datetime(start_date)
                df = df[df['timestamp'] >= start_dt]
            
            if end_date:
                end_dt = pd.to_datetime(end_date)
                df = df[df['timestamp'] <= end_dt]
            
            # Sort by timestamp (newest first) and apply limit
            df = df.sort_values('timestamp', ascending=False)
            if limit:
                df = df.head(limit)
            
            return df
            
        except Exception as e:
            error_msg = f"Failed to retrieve prediction history: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def get_prediction_statistics(self, days: int = 7) -> Dict[str, Any]:
        """
        Get prediction statistics for monitoring
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Dict: Prediction statistics
        """
        try:
            # Get recent predictions
            end_date = datetime.now()
            start_date = end_date - pd.Timedelta(days=days)
            
            df = self.get_prediction_history(
                start_date=start_date.strftime('%Y-%m-%d'),
                end_date=end_date.strftime('%Y-%m-%d')
            )
            
            if df.empty:
                return {
                    'total_predictions': 0,
                    'fraud_predictions': 0,
                    'fraud_rate': 0.0,
                    'avg_processing_time_ms': 0.0,
                    'avg_confidence': 0.0,
                    'period_days': days
                }
            
            # Calculate statistics
            stats = {
                'total_predictions': len(df),
                'fraud_predictions': df['is_fraud'].sum(),
                'fraud_rate': df['is_fraud'].mean(),
                'avg_processing_time_ms': df['processing_time_ms'].mean(),
                'avg_confidence': df['confidence_score'].mean(),
                'avg_fraud_probability': df['fraud_probability'].mean(),
                'period_days': days,
                'date_range': {
                    'start': df['timestamp'].min().isoformat() if not df.empty else None,
                    'end': df['timestamp'].max().isoformat() if not df.empty else None
                },
                'model_versions': df['model_version'].value_counts().to_dict(),
                'processing_time_stats': {
                    'min': df['processing_time_ms'].min(),
                    'max': df['processing_time_ms'].max(),
                    'median': df['processing_time_ms'].median(),
                    'p95': df['processing_time_ms'].quantile(0.95)
                }
            }
            
            return stats
            
        except Exception as e:
            error_msg = f"Failed to calculate prediction statistics: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def export_predictions(self, output_path: str, format: str = 'csv',
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None) -> str:
        """
        Export prediction logs to file
        
        Args:
            output_path: Path for exported file
            format: Export format ('csv' or 'json')
            start_date: Start date filter
            end_date: End date filter
            
        Returns:
            str: Path to exported file
        """
        try:
            df = self.get_prediction_history(
                limit=None,
                start_date=start_date,
                end_date=end_date
            )
            
            output_path = Path(output_path)
            
            if format.lower() == 'csv':
                df.to_csv(output_path, index=False)
            elif format.lower() == 'json':
                df.to_json(output_path, orient='records', date_format='iso', indent=2)
            else:
                raise ValidationError(f"Unsupported export format: {format}")
            
            self.logger.info(f"Exported {len(df)} predictions to: {output_path}")
            
            return str(output_path)
            
        except Exception as e:
            error_msg = f"Failed to export predictions: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _generate_prediction_id(self) -> str:
        """Generate unique prediction ID"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        return f"pred_{timestamp}"
    
    def _hash_features(self, features: Dict[str, Any]) -> str:
        """Create hash of input features for audit trail"""
        import hashlib
        
        # Convert features to sorted string for consistent hashing
        features_str = json.dumps(features, sort_keys=True, default=str)
        return hashlib.md5(features_str.encode()).hexdigest()[:16]