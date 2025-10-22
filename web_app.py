"""
Flask Web Application for Credit Card Fraud Detection System
"""
import os
import json
import base64
from io import BytesIO
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from flask import Flask, render_template, request, jsonify, send_file
from datetime import datetime, timedelta
import logging

# Import our fraud detection modules
from src.fraud_predictor import FraudPredictor
from src.prediction_logger import PredictionLogger
from src.model_persistence import ModelPersistence
from src.data_visualizer import DataVisualizer
from src.data_loader import DataLoader
from src.exceptions import FraudDetectionError
from config import MODEL_FILE, PLOTS_DIR

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'fraud_detection_secret_key_2024'

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
predictor = None
pred_logger = None
model_info = {}

def initialize_system():
    """Initialize the fraud detection system"""
    global predictor, pred_logger, model_info
    
    try:
        # Initialize prediction logger
        pred_logger = PredictionLogger()
        
        # Try to load existing model
        if MODEL_FILE.exists():
            predictor = FraudPredictor()
            model_info = predictor.get_predictor_info()
            logger.info("Fraud detection system initialized successfully")
        else:
            logger.warning("No trained model found. Please train a model first.")
            model_info = {'is_ready': False, 'has_model': False, 'has_preprocessor': False}
            
    except Exception as e:
        logger.error(f"Failed to initialize system: {str(e)}")
        model_info = {'is_ready': False, 'has_model': False, 'has_preprocessor': False}

@app.context_processor
def inject_model_info():
    """Make model_info available to all templates"""
    return dict(model_info=model_info)

@app.route('/')
def dashboard():
    """Main dashboard page"""
    return render_template('dashboard.html', model_info=model_info)

@app.route('/predict')
def predict_page():
    """Prediction interface page"""
    return render_template('predict.html', model_info=model_info)

@app.route('/analytics')
def analytics_page():
    """Analytics and visualizations page"""
    return render_template('analytics.html', model_info=model_info)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for fraud prediction"""
    try:
        if not predictor or not predictor.is_ready:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train a model first.'
            }), 400
        
        # Get transaction data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No transaction data provided'
            }), 400
        
        # Make prediction
        result = predictor.predict_fraud(data)
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_to_native_types(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_native_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native_types(item) for item in obj]
            return obj
        
        # Convert result to native types
        result = convert_to_native_types(result)
        
        # Log the prediction
        pred_logger.log_prediction(result, data)
        
        return jsonify({
            'success': True,
            'prediction': result
        })
        
    except Exception as e:
        logger.error(f"Prediction API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/batch_predict', methods=['POST'])
def api_batch_predict():
    """API endpoint for batch fraud prediction"""
    try:
        if not predictor or not predictor.is_ready:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train a model first.'
            }), 400
        
        # Handle file upload
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file uploaded'
            }), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        # Read the file
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith('.json'):
            df = pd.read_json(file)
        else:
            return jsonify({
                'success': False,
                'error': 'Unsupported file format. Use CSV or JSON.'
            }), 400
        
        # Make batch predictions
        results = predictor.predict_batch(df)
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_to_native_types(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_native_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native_types(item) for item in obj]
            return obj
        
        # Convert results to native types
        results = convert_to_native_types(results)
        
        # Log predictions
        pred_logger.log_batch_predictions(results)
        
        # Calculate summary statistics
        fraud_count = sum(1 for r in results if r['is_fraud'])
        avg_probability = sum(r['fraud_probability'] for r in results) / len(results)
        
        return jsonify({
            'success': True,
            'results': results,
            'summary': {
                'total_transactions': len(results),
                'fraud_predictions': fraud_count,
                'fraud_rate': fraud_count / len(results),
                'average_fraud_probability': avg_probability
            }
        })
        
    except Exception as e:
        logger.error(f"Batch prediction API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/statistics')
def api_statistics():
    """API endpoint for prediction statistics"""
    try:
        days = request.args.get('days', 7, type=int)
        stats = pred_logger.get_prediction_statistics(days=days)
        
        return jsonify({
            'success': True,
            'statistics': stats
        })
        
    except Exception as e:
        logger.error(f"Statistics API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/prediction_history')
def api_prediction_history():
    """API endpoint for prediction history"""
    try:
        limit = request.args.get('limit', 100, type=int)
        days = request.args.get('days', 7, type=int)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        df = pred_logger.get_prediction_history(
            limit=limit,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if df.empty:
            return jsonify({
                'success': True,
                'history': [],
                'count': 0
            })
        
        # Convert to JSON-serializable format
        history = df.to_dict('records')
        
        return jsonify({
            'success': True,
            'history': history,
            'count': len(history)
        })
        
    except Exception as e:
        logger.error(f"History API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/model_info')
def api_model_info():
    """API endpoint for model information"""
    try:
        if predictor:
            info = predictor.get_predictor_info()
        else:
            info = {'is_ready': False, 'error': 'No model loaded'}
        
        # Add additional model information
        if MODEL_FILE.exists():
            persistence = ModelPersistence()
            models_list = persistence.list_saved_models()
            info['available_models'] = models_list
        
        return jsonify({
            'success': True,
            'model_info': info
        })
        
    except Exception as e:
        logger.error(f"Model info API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/visualizations/fraud_trends')
def api_fraud_trends():
    """API endpoint for fraud trends visualization"""
    try:
        days = request.args.get('days', 30, type=int)
        
        # Get prediction history
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        df = pred_logger.get_prediction_history(
            limit=None,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if df.empty:
            return jsonify({
                'success': True,
                'chart_data': {'x': [], 'y': []},
                'message': 'No prediction data available'
            })
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Group by day and calculate fraud rate
        daily_stats = df.groupby(df['timestamp'].dt.date).agg({
            'is_fraud': ['count', 'sum', 'mean']
        }).round(4)
        
        daily_stats.columns = ['total_predictions', 'fraud_count', 'fraud_rate']
        daily_stats = daily_stats.reset_index()
        
        # Create chart data
        chart_data = {
            'dates': daily_stats['timestamp'].astype(str).tolist(),
            'fraud_rates': daily_stats['fraud_rate'].tolist(),
            'total_predictions': daily_stats['total_predictions'].tolist(),
            'fraud_counts': daily_stats['fraud_count'].tolist()
        }
        
        return jsonify({
            'success': True,
            'chart_data': chart_data
        })
        
    except Exception as e:
        logger.error(f"Fraud trends API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/visualizations/probability_distribution')
def api_probability_distribution():
    """API endpoint for fraud probability distribution"""
    try:
        days = request.args.get('days', 7, type=int)
        
        # Get recent predictions
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        df = pred_logger.get_prediction_history(
            limit=1000,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if df.empty:
            return jsonify({
                'success': True,
                'chart_data': {'fraud': [], 'legitimate': []},
                'message': 'No prediction data available'
            })
        
        # Separate fraud and legitimate probabilities
        fraud_probs = df[df['is_fraud'] == True]['fraud_probability'].tolist()
        legit_probs = df[df['is_fraud'] == False]['fraud_probability'].tolist()
        
        return jsonify({
            'success': True,
            'chart_data': {
                'fraud_probabilities': fraud_probs,
                'legitimate_probabilities': legit_probs
            }
        })
        
    except Exception as e:
        logger.error(f"Probability distribution API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/train')
def train_page():
    """Model training interface page"""
    return render_template('train.html', model_info=model_info)

@app.route('/api/train', methods=['POST'])
def api_train():
    """API endpoint to trigger model training"""
    try:
        # This would typically be a background task
        # For now, return a message that training should be done via CLI
        return jsonify({
            'success': False,
            'message': 'Model training should be performed via CLI: python main.py --mode train',
            'cli_command': 'python main.py --mode train --create-plots --feature-analysis'
        })
        
    except Exception as e:
        logger.error(f"Training API error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    # Initialize the system
    initialize_system()
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=8080)