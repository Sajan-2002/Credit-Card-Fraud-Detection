"""
Comprehensive error handling for Credit Card Fraud Detection System
"""
import logging
import time
import functools
from typing import Any, Callable, Optional, Type, Union
import traceback

from .exceptions import FraudDetectionError, DataLoadError, ModelTrainingError, PredictionError, ValidationError


class ErrorHandler:
    """
    Centralized error handling with retry logic and user-friendly messages
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    @staticmethod
    def retry_on_failure(max_retries: int = 3, delay: float = 1.0, 
                        backoff_factor: float = 2.0,
                        exceptions: tuple = (Exception,)):
        """
        Decorator for retrying operations with exponential backoff
        
        Args:
            max_retries: Maximum number of retry attempts
            delay: Initial delay between retries (seconds)
            backoff_factor: Multiplier for delay after each retry
            exceptions: Tuple of exceptions to catch and retry
        """
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs) -> Any:
                logger = logging.getLogger(func.__module__)
                
                for attempt in range(max_retries + 1):
                    try:
                        return func(*args, **kwargs)
                    except exceptions as e:
                        if attempt == max_retries:
                            logger.error(f"Function {func.__name__} failed after {max_retries} retries: {str(e)}")
                            raise
                        
                        wait_time = delay * (backoff_factor ** attempt)
                        logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {str(e)}. "
                                     f"Retrying in {wait_time:.1f} seconds...")
                        time.sleep(wait_time)
                
                return None  # Should never reach here
            
            return wrapper
        return decorator
    
    def handle_data_error(self, error: Exception, context: str = "") -> str:
        """
        Handle data-related errors with user-friendly messages
        
        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred
            
        Returns:
            str: User-friendly error message
        """
        error_msg = str(error)
        
        if isinstance(error, DataLoadError):
            if "kaggle" in error_msg.lower():
                return (f"Failed to download dataset from Kaggle. "
                       f"Please check your Kaggle API credentials and internet connection. "
                       f"Context: {context}")
            elif "file not found" in error_msg.lower():
                return (f"Dataset file not found. Please check the file path or download the dataset first. "
                       f"Context: {context}")
            elif "permission" in error_msg.lower():
                return (f"Permission denied accessing dataset file. Please check file permissions. "
                       f"Context: {context}")
        
        elif isinstance(error, ValidationError):
            if "schema" in error_msg.lower():
                return (f"Dataset format is invalid. Please ensure the dataset has the correct columns "
                       f"(Time, V1-V28, Amount, Class). Context: {context}")
            elif "missing" in error_msg.lower():
                return (f"Dataset contains missing values. Please clean the data before processing. "
                       f"Context: {context}")
        
        # Generic data error
        return f"Data processing error: {error_msg}. Context: {context}"
    
    def handle_model_error(self, error: Exception, context: str = "") -> str:
        """
        Handle model-related errors with user-friendly messages
        
        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred
            
        Returns:
            str: User-friendly error message
        """
        error_msg = str(error)
        
        if isinstance(error, ModelTrainingError):
            if "memory" in error_msg.lower():
                return (f"Insufficient memory for model training. Try reducing the dataset size "
                       f"or using a simpler model. Context: {context}")
            elif "convergence" in error_msg.lower():
                return (f"Model failed to converge. Try adjusting hyperparameters or "
                       f"preprocessing the data differently. Context: {context}")
            elif "xgboost" in error_msg.lower():
                return (f"XGBoost is not available. Please install it with 'pip install xgboost' "
                       f"or use other models. Context: {context}")
        
        elif isinstance(error, PredictionError):
            if "not ready" in error_msg.lower():
                return (f"Model is not loaded or ready for predictions. Please train a model first "
                       f"or check the model file path. Context: {context}")
            elif "feature" in error_msg.lower():
                return (f"Input features don't match the trained model. Please check feature names "
                       f"and data format. Context: {context}")
        
        # Generic model error
        return f"Model error: {error_msg}. Context: {context}"
    
    def handle_prediction_error(self, error: Exception, context: str = "") -> str:
        """
        Handle prediction-related errors with user-friendly messages
        
        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred
            
        Returns:
            str: User-friendly error message
        """
        error_msg = str(error)
        
        if "timeout" in error_msg.lower():
            return (f"Prediction timed out. The model may be too complex or the input too large. "
                   f"Context: {context}")
        elif "format" in error_msg.lower():
            return (f"Invalid input format for prediction. Please provide data in the correct format "
                   f"(JSON dict or pandas DataFrame). Context: {context}")
        elif "threshold" in error_msg.lower():
            return (f"Invalid threshold value. Threshold must be between 0 and 1. "
                   f"Context: {context}")
        
        return f"Prediction error: {error_msg}. Context: {context}"
    
    def log_error_details(self, error: Exception, context: str = "", 
                         include_traceback: bool = True) -> None:
        """
        Log detailed error information for debugging
        
        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred
            include_traceback: Whether to include full traceback
        """
        error_details = {
            'error_type': type(error).__name__,
            'error_message': str(error),
            'context': context,
            'module': getattr(error, '__module__', 'unknown')
        }
        
        self.logger.error(f"Error Details: {error_details}")
        
        if include_traceback:
            self.logger.error(f"Traceback: {traceback.format_exc()}")
    
    def create_error_response(self, error: Exception, context: str = "") -> dict:
        """
        Create standardized error response for API/CLI usage
        
        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred
            
        Returns:
            dict: Standardized error response
        """
        # Determine error category
        if isinstance(error, (DataLoadError, ValidationError)):
            category = "data_error"
            user_message = self.handle_data_error(error, context)
        elif isinstance(error, ModelTrainingError):
            category = "model_error"
            user_message = self.handle_model_error(error, context)
        elif isinstance(error, PredictionError):
            category = "prediction_error"
            user_message = self.handle_prediction_error(error, context)
        else:
            category = "system_error"
            user_message = f"An unexpected error occurred: {str(error)}"
        
        # Log the error
        self.log_error_details(error, context)
        
        return {
            'success': False,
            'error': {
                'category': category,
                'type': type(error).__name__,
                'message': user_message,
                'technical_details': str(error),
                'context': context
            }
        }
    
    @staticmethod
    def safe_execute(func: Callable, *args, default_return=None, 
                    log_errors: bool = True, **kwargs) -> Any:
        """
        Safely execute a function with error handling
        
        Args:
            func: Function to execute
            *args: Function arguments
            default_return: Value to return if function fails
            log_errors: Whether to log errors
            **kwargs: Function keyword arguments
            
        Returns:
            Function result or default_return if error occurs
        """
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if log_errors:
                logger = logging.getLogger(func.__module__ if hasattr(func, '__module__') else __name__)
                logger.error(f"Safe execution failed for {func.__name__}: {str(e)}")
            return default_return
    
    def validate_input_data(self, data: Any, expected_type: Type, 
                           field_name: str = "input") -> None:
        """
        Validate input data type and raise appropriate error
        
        Args:
            data: Data to validate
            expected_type: Expected data type
            field_name: Name of the field being validated
            
        Raises:
            ValidationError: If validation fails
        """
        if not isinstance(data, expected_type):
            raise ValidationError(
                f"Invalid {field_name} type. Expected {expected_type.__name__}, "
                f"got {type(data).__name__}"
            )
    
    def check_file_exists(self, file_path: Union[str, Any], 
                         error_message: Optional[str] = None) -> None:
        """
        Check if file exists and raise appropriate error if not
        
        Args:
            file_path: Path to check
            error_message: Custom error message
            
        Raises:
            DataLoadError: If file doesn't exist
        """
        from pathlib import Path
        
        path = Path(file_path)
        if not path.exists():
            message = error_message or f"Required file not found: {file_path}"
            raise DataLoadError(message)
    
    def check_model_requirements(self, model: Any) -> None:
        """
        Check if model meets basic requirements for fraud detection
        
        Args:
            model: Model to validate
            
        Raises:
            ValidationError: If model doesn't meet requirements
        """
        required_methods = ['predict', 'predict_proba']
        
        for method in required_methods:
            if not hasattr(model, method):
                raise ValidationError(
                    f"Model must have '{method}' method for fraud detection"
                )
        
        # Check if model has classes_ attribute (for sklearn models)
        if hasattr(model, 'classes_') and len(model.classes_) != 2:
            raise ValidationError(
                f"Model must be binary classifier, found {len(model.classes_)} classes"
            )


# Global error handler instance
error_handler = ErrorHandler()

# Convenience functions
def retry_on_network_error(max_retries: int = 3):
    """Decorator for retrying network operations"""
    return ErrorHandler.retry_on_failure(
        max_retries=max_retries,
        delay=2.0,
        exceptions=(ConnectionError, TimeoutError, OSError)
    )

def retry_on_io_error(max_retries: int = 2):
    """Decorator for retrying I/O operations"""
    return ErrorHandler.retry_on_failure(
        max_retries=max_retries,
        delay=0.5,
        exceptions=(IOError, OSError, PermissionError)
    )