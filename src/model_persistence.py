"""
Model persistence functionality for Credit Card Fraud Detection System
"""
import joblib
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import logging

from .exceptions import ValidationError
from config import MODEL_FILE, MODELS_DIR


class ModelPersistence:
    """
    Handles saving and loading of trained models with metadata
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def save_model(self, model: Any, model_metadata: Dict[str, Any],
                  model_path: Optional[str] = None) -> str:
        """
        Save trained model with metadata and version control
        
        Args:
            model: Trained model to save
            model_metadata: Metadata about the model
            model_path: Optional custom path to save model
            
        Returns:
            str: Path to saved model
        """
        try:
            save_path = Path(model_path) if model_path else MODEL_FILE
            
            # Ensure directory exists
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Add timestamp and version info to metadata
            enhanced_metadata = {
                **model_metadata,
                'saved_at': datetime.now().isoformat(),
                'model_type': type(model).__name__,
                'model_file': str(save_path),
                'version': self._generate_version()
            }
            
            # Create model package
            model_package = {
                'model': model,
                'metadata': enhanced_metadata
            }
            
            # Save using joblib for better sklearn compatibility
            joblib.dump(model_package, save_path)
            
            # Save metadata separately as JSON for easy inspection
            metadata_path = save_path.with_suffix('.json')
            with open(metadata_path, 'w') as f:
                # Convert non-serializable objects to strings
                serializable_metadata = self._make_serializable(enhanced_metadata)
                json.dump(serializable_metadata, f, indent=2)
            
            self.logger.info(f"Model saved to: {save_path}")
            self.logger.info(f"Metadata saved to: {metadata_path}")
            
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to save model: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def load_model(self, model_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Load trained model with metadata
        
        Args:
            model_path: Optional path to model file
            
        Returns:
            Dict: Dictionary containing model and metadata
        """
        try:
            load_path = Path(model_path) if model_path else MODEL_FILE
            
            if not load_path.exists():
                raise ValidationError(f"Model file not found: {load_path}")
            
            # Load model package
            model_package = joblib.load(load_path)
            
            # Validate package structure
            if not isinstance(model_package, dict) or 'model' not in model_package:
                raise ValidationError("Invalid model file format")
            
            model = model_package['model']
            metadata = model_package.get('metadata', {})
            
            # Validate model can make predictions
            if not hasattr(model, 'predict') or not hasattr(model, 'predict_proba'):
                raise ValidationError("Loaded object is not a valid classifier model")
            
            self.logger.info(f"Model loaded from: {load_path}")
            self.logger.info(f"Model type: {metadata.get('model_type', 'Unknown')}")
            self.logger.info(f"Model version: {metadata.get('version', 'Unknown')}")
            
            return {
                'model': model,
                'metadata': metadata,
                'load_path': str(load_path)
            }
            
        except Exception as e:
            error_msg = f"Failed to load model: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def save_model_with_preprocessor(self, model: Any, preprocessor: Any,
                                   model_metadata: Dict[str, Any],
                                   model_path: Optional[str] = None) -> str:
        """
        Save model along with its preprocessor
        
        Args:
            model: Trained model
            preprocessor: Fitted preprocessor
            model_metadata: Model metadata
            model_path: Optional custom path
            
        Returns:
            str: Path to saved model
        """
        try:
            save_path = Path(model_path) if model_path else MODEL_FILE
            
            # Enhanced metadata with preprocessor info
            enhanced_metadata = {
                **model_metadata,
                'has_preprocessor': True,
                'preprocessor_type': type(preprocessor).__name__,
                'feature_columns': getattr(preprocessor, 'feature_columns', None)
            }
            
            # Create comprehensive model package
            model_package = {
                'model': model,
                'preprocessor': preprocessor,
                'metadata': enhanced_metadata
            }
            
            # Save the complete package
            joblib.dump(model_package, save_path)
            
            # Save metadata
            metadata_path = save_path.with_suffix('.json')
            with open(metadata_path, 'w') as f:
                serializable_metadata = self._make_serializable(enhanced_metadata)
                json.dump(serializable_metadata, f, indent=2)
            
            self.logger.info(f"Model with preprocessor saved to: {save_path}")
            
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to save model with preprocessor: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def load_model_with_preprocessor(self, model_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Load model along with its preprocessor
        
        Args:
            model_path: Optional path to model file
            
        Returns:
            Dict: Dictionary containing model, preprocessor, and metadata
        """
        try:
            load_path = Path(model_path) if model_path else MODEL_FILE
            
            if not load_path.exists():
                raise ValidationError(f"Model file not found: {load_path}")
            
            # Load model package
            model_package = joblib.load(load_path)
            
            # Validate package structure
            required_keys = ['model', 'metadata']
            for key in required_keys:
                if key not in model_package:
                    raise ValidationError(f"Missing required key in model package: {key}")
            
            model = model_package['model']
            metadata = model_package['metadata']
            preprocessor = model_package.get('preprocessor')
            
            # Validate components
            if not hasattr(model, 'predict'):
                raise ValidationError("Invalid model in package")
            
            if preprocessor and not hasattr(preprocessor, 'transform'):
                raise ValidationError("Invalid preprocessor in package")
            
            result = {
                'model': model,
                'metadata': metadata,
                'load_path': str(load_path)
            }
            
            if preprocessor:
                result['preprocessor'] = preprocessor
                self.logger.info("Model and preprocessor loaded successfully")
            else:
                self.logger.info("Model loaded (no preprocessor included)")
            
            return result
            
        except Exception as e:
            error_msg = f"Failed to load model with preprocessor: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def list_saved_models(self, models_directory: Optional[str] = None) -> Dict[str, Any]:
        """
        List all saved models in the models directory
        
        Args:
            models_directory: Optional custom models directory
            
        Returns:
            Dict: Information about saved models
        """
        try:
            models_dir = Path(models_directory) if models_directory else MODELS_DIR
            
            if not models_dir.exists():
                return {'models': [], 'count': 0}
            
            # Find all .joblib files
            model_files = list(models_dir.glob("*.joblib"))
            
            models_info = []
            for model_file in model_files:
                try:
                    # Try to load metadata
                    metadata_file = model_file.with_suffix('.json')
                    if metadata_file.exists():
                        with open(metadata_file, 'r') as f:
                            metadata = json.load(f)
                    else:
                        # Try to load model to get basic info
                        model_package = joblib.load(model_file)
                        metadata = model_package.get('metadata', {})
                    
                    model_info = {
                        'file_path': str(model_file),
                        'file_size_mb': model_file.stat().st_size / (1024 * 1024),
                        'modified_time': datetime.fromtimestamp(model_file.stat().st_mtime).isoformat(),
                        'model_type': metadata.get('model_type', 'Unknown'),
                        'version': metadata.get('version', 'Unknown'),
                        'saved_at': metadata.get('saved_at', 'Unknown'),
                        'has_preprocessor': metadata.get('has_preprocessor', False)
                    }
                    
                    models_info.append(model_info)
                    
                except Exception as e:
                    self.logger.warning(f"Could not read model info from {model_file}: {str(e)}")
                    continue
            
            # Sort by modification time (newest first)
            models_info.sort(key=lambda x: x['modified_time'], reverse=True)
            
            return {
                'models': models_info,
                'count': len(models_info),
                'directory': str(models_dir)
            }
            
        except Exception as e:
            error_msg = f"Failed to list saved models: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _generate_version(self) -> str:
        """Generate a version string based on timestamp"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def validate_loaded_model(self, model: Any, X_sample: Any = None) -> Dict[str, Any]:
        """
        Validate that a loaded model works correctly
        
        Args:
            model: Loaded model to validate
            X_sample: Optional sample data for testing predictions
            
        Returns:
            Dict: Validation results
        """
        try:
            self.logger.info("Validating loaded model")
            
            validation_results = {
                'is_valid': True,
                'checks_passed': [],
                'checks_failed': [],
                'warnings': []
            }
            
            # Check 1: Model has required methods
            required_methods = ['predict', 'predict_proba']
            for method in required_methods:
                if hasattr(model, method):
                    validation_results['checks_passed'].append(f"Has {method} method")
                else:
                    validation_results['checks_failed'].append(f"Missing {method} method")
                    validation_results['is_valid'] = False
            
            # Check 2: Model can make predictions if sample data provided
            if X_sample is not None and validation_results['is_valid']:
                try:
                    # Test predict method
                    predictions = model.predict(X_sample)
                    if len(predictions) == len(X_sample):
                        validation_results['checks_passed'].append("Predict method works correctly")
                    else:
                        validation_results['checks_failed'].append("Predict method returns wrong shape")
                        validation_results['is_valid'] = False
                    
                    # Test predict_proba method
                    probabilities = model.predict_proba(X_sample)
                    if len(probabilities) == len(X_sample) and probabilities.shape[1] >= 2:
                        validation_results['checks_passed'].append("Predict_proba method works correctly")
                    else:
                        validation_results['checks_failed'].append("Predict_proba method returns wrong shape")
                        validation_results['is_valid'] = False
                    
                    # Check prediction values are valid
                    if not all(pred in [0, 1] for pred in predictions):
                        validation_results['warnings'].append("Predictions contain values other than 0 and 1")
                    
                    # Check probabilities are valid
                    if not all(0 <= prob <= 1 for prob_row in probabilities for prob in prob_row):
                        validation_results['checks_failed'].append("Probabilities contain invalid values")
                        validation_results['is_valid'] = False
                    
                except Exception as e:
                    validation_results['checks_failed'].append(f"Prediction test failed: {str(e)}")
                    validation_results['is_valid'] = False
            
            # Check 3: Model attributes
            if hasattr(model, 'classes_'):
                if len(model.classes_) == 2 and set(model.classes_) == {0, 1}:
                    validation_results['checks_passed'].append("Model has correct classes (0, 1)")
                else:
                    validation_results['warnings'].append(f"Unexpected classes: {model.classes_}")
            
            # Log results
            if validation_results['is_valid']:
                self.logger.info("Model validation passed")
            else:
                self.logger.error(f"Model validation failed: {validation_results['checks_failed']}")
            
            return validation_results
            
        except Exception as e:
            error_msg = f"Model validation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def test_model_performance(self, model: Any, X_test: Any, y_test: Any,
                             expected_min_auc: float = 0.7) -> Dict[str, Any]:
        """
        Test model performance on validation data
        
        Args:
            model: Loaded model to test
            X_test: Test features
            y_test: Test labels
            expected_min_auc: Minimum expected AUC score
            
        Returns:
            Dict: Performance test results
        """
        try:
            from sklearn.metrics import roc_auc_score, accuracy_score
            
            self.logger.info("Testing model performance")
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            # Performance test results
            performance_results = {
                'accuracy': accuracy,
                'auc_score': auc_score,
                'meets_min_auc': auc_score >= expected_min_auc,
                'test_passed': auc_score >= expected_min_auc and accuracy > 0.5,
                'sample_size': len(y_test),
                'fraud_rate': y_test.mean()
            }
            
            if performance_results['test_passed']:
                self.logger.info(f"Performance test passed - AUC: {auc_score:.4f}, Accuracy: {accuracy:.4f}")
            else:
                self.logger.warning(f"Performance test failed - AUC: {auc_score:.4f} (min: {expected_min_auc})")
            
            return performance_results
            
        except Exception as e:
            error_msg = f"Performance test failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def create_fallback_model(self) -> Any:
        """
        Create a simple fallback model for when loading fails
        
        Returns:
            Simple baseline model
        """
        try:
            from sklearn.dummy import DummyClassifier
            
            self.logger.info("Creating fallback model")
            
            # Create a simple baseline model that predicts based on class frequency
            fallback_model = DummyClassifier(strategy='stratified', random_state=42)
            
            # Note: This model needs to be fitted before use
            return fallback_model
            
        except Exception as e:
            error_msg = f"Failed to create fallback model: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def backup_model(self, model_path: Optional[str] = None,
                    backup_suffix: str = "_backup") -> str:
        """
        Create a backup copy of an existing model
        
        Args:
            model_path: Path to model to backup
            backup_suffix: Suffix to add to backup filename
            
        Returns:
            str: Path to backup file
        """
        try:
            source_path = Path(model_path) if model_path else MODEL_FILE
            
            if not source_path.exists():
                raise ValidationError(f"Source model file not found: {source_path}")
            
            # Create backup filename
            backup_path = source_path.with_name(
                source_path.stem + backup_suffix + source_path.suffix
            )
            
            # Copy the model file
            import shutil
            shutil.copy2(source_path, backup_path)
            
            # Copy metadata file if it exists
            metadata_source = source_path.with_suffix('.json')
            if metadata_source.exists():
                metadata_backup = backup_path.with_suffix('.json')
                shutil.copy2(metadata_source, metadata_backup)
            
            self.logger.info(f"Model backed up to: {backup_path}")
            
            return str(backup_path)
            
        except Exception as e:
            error_msg = f"Failed to backup model: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _make_serializable(self, obj: Any) -> Any:
        """Convert non-serializable objects to serializable format"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif hasattr(obj, 'tolist'):  # numpy arrays
            return obj.tolist()
        elif not isinstance(obj, (str, int, float, bool, type(None))):
            return str(obj)
        else:
            return obj