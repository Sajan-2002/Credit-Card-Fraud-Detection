# Credit Card Fraud Detection - Usage Guide

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Your First Model
```bash
# Full training pipeline with visualizations
python main.py --mode train --create-plots --feature-analysis

# Quick training (minimal)
python main.py --mode train
```

### 3. Make Predictions

#### Command Line
```bash
# Interactive mode
python main.py --mode predict

# Batch predictions from CSV file
python main.py --mode predict --input-file transactions.csv --output-file results.csv

# Check system status
python main.py --mode info
```

#### Web Interface
```bash
# Start the web application
python web_app.py

# Open browser to: http://localhost:5000
```

**Web Features:**
- 📊 **Dashboard**: Real-time statistics and fraud trends
- 🔍 **Predict**: Interactive single/batch fraud prediction
- 📈 **Analytics**: Comprehensive visualizations and data analysis  
- ⚙️ **Train**: Model training instructions and monitoring

## Dataset Integration

The system automatically downloads the Kaggle Credit Card Fraud dataset:
```python
import kagglehub
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
```

## Key Features

✅ **Automatic Kaggle Integration** - Downloads mlg-ulb/creditcardfraud dataset  
✅ **Multiple ML Models** - Logistic Regression, Random Forest, XGBoost  
✅ **Real-time Predictions** - Sub-100ms fraud scoring  
✅ **Comprehensive Evaluation** - AUC-ROC, F1-score, confusion matrices  
✅ **Model Persistence** - Save/load trained models  
✅ **Audit Logging** - Complete prediction history  
✅ **Rich Visualizations** - EDA plots, ROC curves, feature importance  

## Example Prediction Input

For interactive predictions, use JSON format:
```json
{
  "Time": 0,
  "V1": -1.359807,
  "V2": -0.072781,
  "V3": 2.536347,
  "V4": 1.378155,
  "V5": -0.338321,
  "V6": 0.462388,
  "V7": 0.239599,
  "V8": 0.098698,
  "V9": 0.363787,
  "V10": 0.090794,
  "V11": -0.551600,
  "V12": -0.617801,
  "V13": -0.991390,
  "V14": -0.311169,
  "V15": 1.468177,
  "V16": -0.470401,
  "V17": 0.207971,
  "V18": 0.025791,
  "V19": 0.403993,
  "V20": 0.251412,
  "V21": -0.018307,
  "V22": 0.277838,
  "V23": -0.110474,
  "V24": 0.066928,
  "V25": 0.128539,
  "V26": -0.189115,
  "V27": 0.133558,
  "V28": -0.021053,
  "Amount": 149.62
}
```

## Configuration

Customize behavior via environment variables:
```bash
export MIN_AUC_SCORE=0.90
export DEFAULT_THRESHOLD=0.3
export RF_N_ESTIMATORS=200
```

Or create `fraud_detection_config.json`:
```json
{
  "evaluation_params": {
    "min_auc_score": 0.90
  },
  "prediction_params": {
    "default_threshold": 0.3
  }
}
```

## Advanced Usage

### Hyperparameter Tuning
```bash
python main.py --mode train --hyperparameter-tuning --create-plots
```

### Feature Engineering
```bash
python main.py --mode train --feature-engineering --feature-analysis
```

### Custom Dataset Path
```bash
python main.py --mode train --data-path /path/to/your/dataset.csv
```

## Output Files

- **Models**: `models/fraud_detection_model.joblib`
- **Logs**: `logs/fraud_detection.log`
- **Predictions**: `logs/predictions.csv`
- **Plots**: `plots/` directory
- **Results**: Specified output file or `prediction_results.csv`

## Monitoring

Check prediction statistics:
```python
from src.prediction_logger import PredictionLogger
logger = PredictionLogger()
stats = logger.get_prediction_statistics(days=7)
print(f"Fraud rate: {stats['fraud_rate']:.2%}")
```

## Troubleshooting

1. **Kaggle API Issues**: Ensure `~/.kaggle/kaggle.json` exists with valid credentials
2. **Memory Errors**: Reduce dataset size or use simpler models
3. **Import Errors**: Check all dependencies are installed: `pip install -r requirements.txt`
4. **XGBoost Missing**: Install with `pip install xgboost`

The system is production-ready with comprehensive error handling, logging, and monitoring capabilities!