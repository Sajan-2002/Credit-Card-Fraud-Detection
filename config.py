"""
Configuration settings for Credit Card Fraud Detection System
"""
import os
from pathlib import Path
import json
from typing import Dict, Any

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
PLOTS_DIR = PROJECT_ROOT / "plots"

# Kaggle dataset configuration
KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "mlg-ulb/creditcardfraud")

# Model configuration
MODEL_PARAMS = {
    'logistic_regression': {
        'C': 1.0,
        'max_iter': 1000,
        'random_state': 42
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42,
        'n_jobs': -1
    },
    'xgboost': {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'random_state': 42
    }
}

# Data preprocessing configuration
PREPROCESSING_PARAMS = {
    'test_size': 0.2,
    'validation_size': 0.2,
    'random_state': 42,
    'stratify': True
}

# Model evaluation configuration
EVALUATION_PARAMS = {
    'cv_folds': 5,
    'scoring_metrics': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
    'threshold_optimization': True,
    'min_auc_score': 0.85
}

# Prediction configuration
PREDICTION_PARAMS = {
    'default_threshold': 0.5,
    'max_prediction_time_ms': 100,
    'batch_size': 1000
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': LOGS_DIR / 'fraud_detection.log'
}

# File paths
MODEL_FILE = MODELS_DIR / "fraud_detection_model.joblib"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.joblib"
SCALER_FILE = MODELS_DIR / "scaler.joblib"
PREDICTIONS_LOG = LOGS_DIR / "predictions.csv"

# Environment variable overrides
def get_env_float(key: str, default: float) -> float:
    """Get float value from environment variable with fallback"""
    try:
        return float(os.getenv(key, default))
    except (ValueError, TypeError):
        return default

def get_env_int(key: str, default: int) -> int:
    """Get integer value from environment variable with fallback"""
    try:
        return int(os.getenv(key, default))
    except (ValueError, TypeError):
        return default

def get_env_bool(key: str, default: bool) -> bool:
    """Get boolean value from environment variable with fallback"""
    value = os.getenv(key, str(default)).lower()
    return value in ('true', '1', 'yes', 'on')

# Apply environment variable overrides
MODEL_PARAMS['logistic_regression']['C'] = get_env_float('LR_C', MODEL_PARAMS['logistic_regression']['C'])
MODEL_PARAMS['random_forest']['n_estimators'] = get_env_int('RF_N_ESTIMATORS', MODEL_PARAMS['random_forest']['n_estimators'])
MODEL_PARAMS['xgboost']['n_estimators'] = get_env_int('XGB_N_ESTIMATORS', MODEL_PARAMS['xgboost']['n_estimators'])

PREPROCESSING_PARAMS['test_size'] = get_env_float('TEST_SIZE', PREPROCESSING_PARAMS['test_size'])
EVALUATION_PARAMS['min_auc_score'] = get_env_float('MIN_AUC_SCORE', EVALUATION_PARAMS['min_auc_score'])
PREDICTION_PARAMS['default_threshold'] = get_env_float('DEFAULT_THRESHOLD', PREDICTION_PARAMS['default_threshold'])

# Configuration file support
CONFIG_FILE = PROJECT_ROOT / "fraud_detection_config.json"

def load_config_file() -> Dict[str, Any]:
    """Load configuration from JSON file if it exists"""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load config file {CONFIG_FILE}: {e}")
    return {}

def save_config_file(config: Dict[str, Any]) -> None:
    """Save configuration to JSON file"""
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)
    except IOError as e:
        print(f"Warning: Could not save config file {CONFIG_FILE}: {e}")

def get_config_summary() -> Dict[str, Any]:
    """Get summary of current configuration"""
    return {
        'project_root': str(PROJECT_ROOT),
        'data_directory': str(DATA_DIR),
        'models_directory': str(MODELS_DIR),
        'kaggle_dataset': KAGGLE_DATASET,
        'model_params': MODEL_PARAMS,
        'preprocessing_params': PREPROCESSING_PARAMS,
        'evaluation_params': EVALUATION_PARAMS,
        'prediction_params': PREDICTION_PARAMS,
        'logging_config': LOGGING_CONFIG
    }

# Load any configuration overrides from file
file_config = load_config_file()
if file_config:
    # Apply file-based configuration overrides
    if 'model_params' in file_config:
        for model_name, params in file_config['model_params'].items():
            if model_name in MODEL_PARAMS:
                MODEL_PARAMS[model_name].update(params)
    
    if 'preprocessing_params' in file_config:
        PREPROCESSING_PARAMS.update(file_config['preprocessing_params'])
    
    if 'evaluation_params' in file_config:
        EVALUATION_PARAMS.update(file_config['evaluation_params'])
    
    if 'prediction_params' in file_config:
        PREDICTION_PARAMS.update(file_config['prediction_params'])

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, PLOTS_DIR]:
    directory.mkdir(exist_ok=True)