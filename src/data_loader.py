"""
Data loading functionality for Credit Card Fraud Detection System
"""
import os
import pandas as pd
import kagglehub
from pathlib import Path
from typing import Dict, Optional
import logging

from .exceptions import DataLoadError, ValidationError
from config import KAGGLE_DATASET, DATA_DIR

class DataLoader:
    """
    Handles downloading and loading of the Kaggle credit card fraud dataset
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.dataset_path = None
        
    def download_dataset(self) -> str:
        """
        Download the credit card fraud dataset from Kaggle using kagglehub
        
        Returns:
            str: Path to the downloaded dataset directory
            
        Raises:
            DataLoadError: If dataset download fails
        """
        try:
            self.logger.info(f"Downloading dataset: {KAGGLE_DATASET}")
            
            # Download latest version of the dataset
            path = kagglehub.dataset_download(KAGGLE_DATASET)
            
            self.logger.info(f"Dataset downloaded to: {path}")
            self.dataset_path = path
            
            return path
            
        except Exception as e:
            error_msg = f"Failed to download dataset {KAGGLE_DATASET}: {str(e)}"
            self.logger.error(error_msg)
            raise DataLoadError(error_msg) from e
    
    def load_data(self, path: Optional[str] = None) -> pd.DataFrame:
        """
        Load the credit card fraud dataset from the specified path
        
        Args:
            path: Optional path to dataset. If None, uses downloaded dataset path
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            DataLoadError: If data loading fails
        """
        try:
            # Use provided path or downloaded dataset path
            if path is None:
                if self.dataset_path is None:
                    self.logger.info("No dataset path provided, downloading dataset...")
                    path = self.download_dataset()
                else:
                    path = self.dataset_path
            
            # Look for CSV files in the dataset directory
            dataset_dir = Path(path)
            csv_files = list(dataset_dir.glob("*.csv"))
            
            if not csv_files:
                raise DataLoadError(f"No CSV files found in {dataset_dir}")
            
            # Load the first CSV file (should be creditcard.csv)
            csv_file = csv_files[0]
            self.logger.info(f"Loading data from: {csv_file}")
            
            df = pd.read_csv(csv_file)
            
            self.logger.info(f"Successfully loaded dataset with shape: {df.shape}")
            
            return df
            
        except pd.errors.EmptyDataError:
            error_msg = f"Dataset file is empty: {csv_file}"
            self.logger.error(error_msg)
            raise DataLoadError(error_msg)
            
        except pd.errors.ParserError as e:
            error_msg = f"Failed to parse CSV file: {str(e)}"
            self.logger.error(error_msg)
            raise DataLoadError(error_msg) from e
            
        except Exception as e:
            error_msg = f"Failed to load dataset: {str(e)}"
            self.logger.error(error_msg)
            raise DataLoadError(error_msg) from e
    
    def get_dataset_info(self, df: pd.DataFrame) -> Dict:
        """
        Extract and return information about the dataset
        
        Args:
            df: The loaded dataset
            
        Returns:
            Dict: Dataset information including shape, columns, data types, etc.
        """
        try:
            info = {
                'shape': df.shape,
                'columns': df.columns.tolist(),
                'dtypes': df.dtypes.to_dict(),
                'missing_values': df.isnull().sum().to_dict(),
                'memory_usage': df.memory_usage(deep=True).sum(),
                'fraud_count': df['Class'].sum() if 'Class' in df.columns else None,
                'legitimate_count': (df['Class'] == 0).sum() if 'Class' in df.columns else None,
                'fraud_percentage': (df['Class'].mean() * 100) if 'Class' in df.columns else None
            }
            
            self.logger.info("Dataset information extracted successfully")
            return info
            
        except Exception as e:
            error_msg = f"Failed to extract dataset information: {str(e)}"
            self.logger.error(error_msg)
            raise DataLoadError(error_msg) from e
    
    def validate_dataset_schema(self, df: pd.DataFrame) -> bool:
        """
        Validate that the dataset has the expected schema for credit card fraud detection
        
        Args:
            df: Dataset to validate
            
        Returns:
            bool: True if schema is valid
            
        Raises:
            ValidationError: If schema validation fails
        """
        try:
            expected_columns = ['Time', 'Amount', 'Class'] + [f'V{i}' for i in range(1, 29)]
            
            # Check if all expected columns are present
            missing_columns = set(expected_columns) - set(df.columns)
            if missing_columns:
                raise ValidationError(f"Missing required columns: {missing_columns}")
            
            # Check data types
            if not pd.api.types.is_numeric_dtype(df['Time']):
                raise ValidationError("'Time' column must be numeric")
            
            if not pd.api.types.is_numeric_dtype(df['Amount']):
                raise ValidationError("'Amount' column must be numeric")
            
            if not pd.api.types.is_integer_dtype(df['Class']):
                raise ValidationError("'Class' column must be integer (0 or 1)")
            
            # Check Class column values
            unique_classes = df['Class'].unique()
            if not set(unique_classes).issubset({0, 1}):
                raise ValidationError(f"'Class' column must contain only 0 and 1, found: {unique_classes}")
            
            # Check for V1-V28 columns are numeric
            for i in range(1, 29):
                col = f'V{i}'
                if not pd.api.types.is_numeric_dtype(df[col]):
                    raise ValidationError(f"Column '{col}' must be numeric")
            
            self.logger.info("Dataset schema validation passed")
            return True
            
        except ValidationError:
            raise
        except Exception as e:
            error_msg = f"Schema validation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def check_data_quality(self, df: pd.DataFrame) -> Dict:
        """
        Perform comprehensive data quality checks
        
        Args:
            df: Dataset to check
            
        Returns:
            Dict: Data quality report
        """
        try:
            quality_report = {
                'total_records': len(df),
                'missing_values': df.isnull().sum().to_dict(),
                'duplicate_records': df.duplicated().sum(),
                'negative_amounts': (df['Amount'] < 0).sum() if 'Amount' in df.columns else 0,
                'zero_amounts': (df['Amount'] == 0).sum() if 'Amount' in df.columns else 0,
                'class_distribution': df['Class'].value_counts().to_dict() if 'Class' in df.columns else {},
                'time_range': {
                    'min': df['Time'].min() if 'Time' in df.columns else None,
                    'max': df['Time'].max() if 'Time' in df.columns else None
                },
                'amount_statistics': {
                    'min': df['Amount'].min() if 'Amount' in df.columns else None,
                    'max': df['Amount'].max() if 'Amount' in df.columns else None,
                    'mean': df['Amount'].mean() if 'Amount' in df.columns else None,
                    'std': df['Amount'].std() if 'Amount' in df.columns else None
                }
            }
            
            # Check for potential data quality issues
            issues = []
            
            if quality_report['missing_values'] and any(quality_report['missing_values'].values()):
                issues.append("Dataset contains missing values")
            
            if quality_report['duplicate_records'] > 0:
                issues.append(f"Dataset contains {quality_report['duplicate_records']} duplicate records")
            
            if quality_report['negative_amounts'] > 0:
                issues.append(f"Dataset contains {quality_report['negative_amounts']} negative amounts")
            
            # Check class imbalance
            if 'Class' in df.columns:
                fraud_percentage = (df['Class'].sum() / len(df)) * 100
                if fraud_percentage < 0.1:
                    issues.append(f"Severe class imbalance: only {fraud_percentage:.3f}% fraud cases")
                elif fraud_percentage > 50:
                    issues.append(f"Unusual class distribution: {fraud_percentage:.1f}% fraud cases")
            
            quality_report['issues'] = issues
            
            self.logger.info(f"Data quality check completed. Found {len(issues)} issues.")
            return quality_report
            
        except Exception as e:
            error_msg = f"Data quality check failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def generate_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate comprehensive summary statistics for the dataset
        
        Args:
            df: Dataset to summarize
            
        Returns:
            Dict: Summary statistics
        """
        try:
            summary = {
                'basic_info': {
                    'shape': df.shape,
                    'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
                    'columns': df.columns.tolist()
                },
                'numerical_summary': df.describe().to_dict(),
                'missing_data': {
                    'total_missing': df.isnull().sum().sum(),
                    'missing_by_column': df.isnull().sum().to_dict(),
                    'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict()
                }
            }
            
            # Add fraud-specific statistics if Class column exists
            if 'Class' in df.columns:
                fraud_stats = {
                    'total_transactions': len(df),
                    'fraud_transactions': df['Class'].sum(),
                    'legitimate_transactions': (df['Class'] == 0).sum(),
                    'fraud_percentage': (df['Class'].mean() * 100),
                    'fraud_amount_stats': df[df['Class'] == 1]['Amount'].describe().to_dict() if 'Amount' in df.columns else {},
                    'legitimate_amount_stats': df[df['Class'] == 0]['Amount'].describe().to_dict() if 'Amount' in df.columns else {}
                }
                summary['fraud_analysis'] = fraud_stats
            
            self.logger.info("Data summary generated successfully")
            return summary
            
        except Exception as e:
            error_msg = f"Failed to generate data summary: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def save_dataset_locally(self, df: pd.DataFrame, filename: str = "creditcard.csv") -> str:
        """
        Save the dataset to local data directory
        
        Args:
            df: Dataset to save
            filename: Name of the file to save
            
        Returns:
            str: Path to saved file
        """
        try:
            filepath = DATA_DIR / filename
            df.to_csv(filepath, index=False)
            
            self.logger.info(f"Dataset saved to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            error_msg = f"Failed to save dataset: {str(e)}"
            self.logger.error(error_msg)
            raise DataLoadError(error_msg) from e