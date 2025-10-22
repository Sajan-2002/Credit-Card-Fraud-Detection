"""
Data preprocessing functionality for Credit Card Fraud Detection System
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional
import logging
import joblib

from .exceptions import ValidationError
from config import PREPROCESSING_PARAMS, SCALER_FILE


class DataPreprocessor:
    """
    Handles data preprocessing including scaling, splitting, and feature engineering
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_fitted = False
        
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit the preprocessor and transform the data with train/validation/test splits
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        try:
            self.logger.info("Starting data preprocessing and splitting")
            
            # Store feature columns
            self.feature_columns = X.columns.tolist()
            
            # First split: separate test set
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y,
                test_size=PREPROCESSING_PARAMS['test_size'],
                random_state=PREPROCESSING_PARAMS['random_state'],
                stratify=y if PREPROCESSING_PARAMS['stratify'] else None
            )
            
            # Second split: separate train and validation from remaining data
            val_size = PREPROCESSING_PARAMS['validation_size'] / (1 - PREPROCESSING_PARAMS['test_size'])
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_size,
                random_state=PREPROCESSING_PARAMS['random_state'],
                stratify=y_temp if PREPROCESSING_PARAMS['stratify'] else None
            )
            
            self.logger.info(f"Data split - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
            
            # Fit scaler on training data only
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)
            
            self.is_fitted = True
            
            self.logger.info("Data preprocessing completed successfully")
            
            return X_train_scaled, X_val_scaled, X_test_scaled, y_train.values, y_val.values, y_test.values
            
        except Exception as e:
            error_msg = f"Data preprocessing failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted preprocessor
        
        Args:
            X: Feature matrix to transform
            
        Returns:
            np.ndarray: Scaled feature matrix
        """
        try:
            if not self.is_fitted:
                raise ValidationError("Preprocessor must be fitted before transform")
            
            # Validate feature columns match
            if self.feature_columns and list(X.columns) != self.feature_columns:
                raise ValidationError(f"Feature columns mismatch. Expected: {self.feature_columns}, Got: {list(X.columns)}")
            
            X_scaled = self.scaler.transform(X)
            
            self.logger.info(f"Transformed data with shape: {X_scaled.shape}")
            return X_scaled
            
        except Exception as e:
            error_msg = f"Data transformation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target from raw dataset
        
        Args:
            df: Raw dataset
            
        Returns:
            Tuple: (X, y) - features and target
        """
        try:
            # Separate features and target
            if 'Class' not in df.columns:
                raise ValidationError("Target column 'Class' not found in dataset")
            
            X = df.drop('Class', axis=1)
            y = df['Class']
            
            self.logger.info(f"Prepared features: {X.shape}, Target: {y.shape}")
            self.logger.info(f"Class distribution - Fraud: {y.sum()}, Legitimate: {(y == 0).sum()}")
            
            return X, y
            
        except Exception as e:
            error_msg = f"Feature preparation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform feature engineering on the dataset
        
        Args:
            df: Input dataset
            
        Returns:
            pd.DataFrame: Dataset with engineered features
        """
        try:
            df_engineered = df.copy()
            
            # Log transform for Amount (add 1 to handle zeros)
            if 'Amount' in df_engineered.columns:
                df_engineered['Amount_log'] = np.log1p(df_engineered['Amount'])
            
            # Time-based features
            if 'Time' in df_engineered.columns:
                # Convert to hours
                df_engineered['Time_hours'] = df_engineered['Time'] / 3600
                
                # Create time of day categories
                df_engineered['Time_of_day'] = pd.cut(
                    df_engineered['Time_hours'] % 24,
                    bins=[0, 6, 12, 18, 24],
                    labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                    include_lowest=True
                )
                
                # One-hot encode time of day
                time_dummies = pd.get_dummies(df_engineered['Time_of_day'], prefix='Time')
                df_engineered = pd.concat([df_engineered, time_dummies], axis=1)
                df_engineered.drop(['Time_of_day'], axis=1, inplace=True)
            
            # Amount-based features
            if 'Amount' in df_engineered.columns:
                # Amount categories
                df_engineered['Amount_category'] = pd.cut(
                    df_engineered['Amount'],
                    bins=[0, 10, 100, 1000, float('inf')],
                    labels=['Very_Low', 'Low', 'Medium', 'High'],
                    include_lowest=True
                )
                
                # One-hot encode amount categories
                amount_dummies = pd.get_dummies(df_engineered['Amount_category'], prefix='Amount')
                df_engineered = pd.concat([df_engineered, amount_dummies], axis=1)
                df_engineered.drop(['Amount_category'], axis=1, inplace=True)
            
            self.logger.info(f"Feature engineering completed. New shape: {df_engineered.shape}")
            
            return df_engineered
            
        except Exception as e:
            error_msg = f"Feature engineering failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def get_feature_names(self) -> Optional[list]:
        """
        Get the names of features used in preprocessing
        
        Returns:
            list: Feature column names
        """
        return self.feature_columns
    
    def save_preprocessor(self, path: Optional[str] = None) -> None:
        """
        Save the fitted preprocessor to disk
        
        Args:
            path: Optional path to save preprocessor. If None, uses default path
        """
        try:
            if not self.is_fitted:
                raise ValidationError("Cannot save unfitted preprocessor")
            
            save_path = path or SCALER_FILE
            
            # Create preprocessor state dictionary
            preprocessor_state = {
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'is_fitted': self.is_fitted,
                'preprocessing_params': PREPROCESSING_PARAMS
            }
            
            joblib.dump(preprocessor_state, save_path)
            
            self.logger.info(f"Preprocessor saved to: {save_path}")
            
        except Exception as e:
            error_msg = f"Failed to save preprocessor: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def load_preprocessor(self, path: Optional[str] = None) -> None:
        """
        Load a fitted preprocessor from disk
        
        Args:
            path: Optional path to load preprocessor from. If None, uses default path
        """
        try:
            load_path = path or SCALER_FILE
            
            if not load_path.exists():
                raise ValidationError(f"Preprocessor file not found: {load_path}")
            
            # Load preprocessor state
            preprocessor_state = joblib.load(load_path)
            
            # Restore state
            self.scaler = preprocessor_state['scaler']
            self.feature_columns = preprocessor_state['feature_columns']
            self.is_fitted = preprocessor_state['is_fitted']
            
            # Validate loaded preprocessor
            if not self.is_fitted:
                raise ValidationError("Loaded preprocessor is not fitted")
            
            if not hasattr(self.scaler, 'mean_') or not hasattr(self.scaler, 'scale_'):
                raise ValidationError("Loaded scaler is not properly fitted")
            
            self.logger.info(f"Preprocessor loaded from: {load_path}")
            self.logger.info(f"Loaded {len(self.feature_columns)} feature columns")
            
        except Exception as e:
            error_msg = f"Failed to load preprocessor: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def validate_loaded_preprocessor(self, X_sample: pd.DataFrame) -> bool:
        """
        Validate that the loaded preprocessor works correctly
        
        Args:
            X_sample: Sample data to test preprocessing
            
        Returns:
            bool: True if validation passes
        """
        try:
            if not self.is_fitted:
                raise ValidationError("Preprocessor is not fitted")
            
            # Test transformation
            X_transformed = self.transform(X_sample)
            
            # Check output shape
            if X_transformed.shape[1] != len(self.feature_columns):
                raise ValidationError("Transformed data has incorrect number of features")
            
            # Check for NaN or infinite values
            if np.any(np.isnan(X_transformed)) or np.any(np.isinf(X_transformed)):
                raise ValidationError("Transformation produced NaN or infinite values")
            
            self.logger.info("Preprocessor validation passed")
            return True
            
        except Exception as e:
            error_msg = f"Preprocessor validation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def get_preprocessing_info(self) -> dict:
        """
        Get information about the preprocessing configuration
        
        Returns:
            dict: Preprocessing information
        """
        return {
            'is_fitted': self.is_fitted,
            'feature_columns': self.feature_columns,
            'n_features': len(self.feature_columns) if self.feature_columns else None,
            'scaler_params': {
                'mean': self.scaler.mean_.tolist() if self.is_fitted else None,
                'scale': self.scaler.scale_.tolist() if self.is_fitted else None
            },
            'preprocessing_config': PREPROCESSING_PARAMS
        }