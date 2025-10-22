"""
Custom exception classes for the Credit Card Fraud Detection System
"""

class FraudDetectionError(Exception):
    """Base exception class for fraud detection system"""
    pass

class DataLoadError(FraudDetectionError):
    """Exception raised when data loading fails"""
    pass

class ModelTrainingError(FraudDetectionError):
    """Exception raised when model training fails"""
    pass

class PredictionError(FraudDetectionError):
    """Exception raised when prediction fails"""
    pass

class ValidationError(FraudDetectionError):
    """Exception raised when data validation fails"""
    pass