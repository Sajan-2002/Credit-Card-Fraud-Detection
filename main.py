"""
Main application for Credit Card Fraud Detection System
"""
import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

# Import our modules
from src.data_loader import DataLoader
from src.data_preprocessor import DataPreprocessor
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from src.model_persistence import ModelPersistence
from src.fraud_predictor import FraudPredictor
from src.prediction_logger import PredictionLogger
from src.data_visualizer import DataVisualizer
from src.feature_analyzer import FeatureAnalyzer
from src.exceptions import FraudDetectionError
from config import LOGGING_CONFIG, MODEL_FILE, PREPROCESSOR_FILE


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, LOGGING_CONFIG['level']),
        format=LOGGING_CONFIG['format'],
        handlers=[
            logging.FileHandler(LOGGING_CONFIG['log_file']),
            logging.StreamHandler(sys.stdout)
        ]
    )


def train_model(args):
    """
    Main training pipeline
    
    Args:
        args: Command line arguments
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting fraud detection model training pipeline")
    
    try:
        # 1. Load data
        logger.info("Step 1: Loading dataset")
        data_loader = DataLoader()
        
        if args.data_path:
            df = data_loader.load_data(args.data_path)
        else:
            # Download from Kaggle
            dataset_path = data_loader.download_dataset()
            df = data_loader.load_data(dataset_path)
        
        # Get dataset info
        dataset_info = data_loader.get_dataset_info(df)
        logger.info(f"Dataset loaded: {dataset_info['shape']} with {dataset_info['fraud_percentage']:.3f}% fraud rate")
        
        # Validate dataset
        data_loader.validate_dataset_schema(df)
        quality_report = data_loader.check_data_quality(df)
        
        if quality_report['issues']:
            logger.warning(f"Data quality issues found: {quality_report['issues']}")
        
        # 2. Create visualizations if requested
        if args.create_plots:
            logger.info("Step 2: Creating exploratory data analysis plots")
            visualizer = DataVisualizer()
            visualizer.create_eda_summary(df)
        
        # 3. Preprocess data
        logger.info("Step 3: Preprocessing data")
        preprocessor = DataPreprocessor()
        
        # Feature engineering if requested
        if args.feature_engineering:
            df = preprocessor.engineer_features(df)
        
        # Prepare features and target
        X, y = preprocessor.prepare_features(df)
        
        # Split and scale data
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.fit_transform(X, y)
        
        # Save preprocessor
        preprocessor.save_preprocessor()
        logger.info("Preprocessor saved")
        
        # 4. Train models
        logger.info("Step 4: Training machine learning models")
        trainer = ModelTrainer()
        
        # Train multiple models
        model_results = trainer.train_models(X_train, y_train, X_val, y_val)
        
        # Select best model
        best_model = trainer.select_best_model(model_results, X_val, y_val)
        logger.info(f"Best model selected: {trainer.best_model_name}")
        
        # Hyperparameter tuning if requested
        if args.hyperparameter_tuning:
            logger.info("Performing hyperparameter tuning")
            tuned_model = trainer.hyperparameter_tuning(trainer.best_model_name, X_train, y_train)
            best_model = tuned_model
        
        # 5. Evaluate model
        logger.info("Step 5: Evaluating model performance")
        evaluator = ModelEvaluator()
        
        # Evaluate on test set
        evaluation_results = evaluator.evaluate_model(best_model, X_test, y_test)
        
        # Print evaluation report
        report = evaluator.generate_evaluation_report(evaluation_results, trainer.best_model_name)
        print(report)
        
        # Create evaluation plots
        if args.create_plots:
            evaluator.plot_confusion_matrix(y_test, evaluation_results['predictions']['binary_predictions'], 
                                          trainer.best_model_name)
            evaluator.plot_roc_curve(y_test, evaluation_results['predictions']['probabilities'], 
                                   trainer.best_model_name)
            evaluator.plot_precision_recall_curve(y_test, evaluation_results['predictions']['probabilities'], 
                                                 trainer.best_model_name)
        
        # 6. Feature importance analysis
        if args.feature_analysis:
            logger.info("Step 6: Analyzing feature importance")
            analyzer = FeatureAnalyzer()
            
            feature_importance = trainer.get_feature_importance()
            feature_names = preprocessor.get_feature_names()
            
            importance_analysis = analyzer.analyze_feature_importance(feature_importance, feature_names)
            insights = analyzer.get_feature_insights(feature_importance, feature_names)
            
            print("\n=== FEATURE IMPORTANCE INSIGHTS ===")
            for finding in insights['key_findings']:
                print(f"- {finding}")
            
            if args.create_plots:
                analyzer.plot_feature_importance(feature_importance, feature_names)
        
        # 7. Save model
        logger.info("Step 7: Saving trained model")
        persistence = ModelPersistence()
        
        model_metadata = {
            'model_name': trainer.best_model_name,
            'training_samples': len(X_train),
            'test_auc': evaluation_results['basic_metrics']['auc_roc'],
            'test_f1': evaluation_results['basic_metrics']['f1_score'],
            'feature_count': X_train.shape[1],
            'fraud_rate': y_train.mean(),
            'meets_requirements': evaluation_results['meets_requirements']
        }
        
        model_path = persistence.save_model_with_preprocessor(best_model, preprocessor, model_metadata)
        logger.info(f"Model saved to: {model_path}")
        
        # 8. Final validation
        logger.info("Step 8: Validating saved model")
        loaded_package = persistence.load_model_with_preprocessor()
        validation_results = persistence.validate_loaded_model(loaded_package['model'], X_test[:10])
        
        if validation_results['is_valid']:
            logger.info("Model validation passed - training pipeline completed successfully!")
        else:
            logger.error(f"Model validation failed: {validation_results['checks_failed']}")
        
        print(f"\n=== TRAINING COMPLETED ===")
        print(f"Best Model: {trainer.best_model_name}")
        print(f"Test AUC: {evaluation_results['basic_metrics']['auc_roc']:.4f}")
        print(f"Test F1-Score: {evaluation_results['basic_metrics']['f1_score']:.4f}")
        print(f"Model saved to: {model_path}")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        raise


def predict_transactions(args):
    """
    Prediction pipeline for new transactions
    
    Args:
        args: Command line arguments
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting fraud prediction pipeline")
    
    try:
        # Initialize predictor
        predictor = FraudPredictor(args.model_path)
        
        if not predictor.is_ready:
            raise FraudDetectionError("Predictor not ready - model not loaded")
        
        # Initialize logger
        pred_logger = PredictionLogger()
        
        if args.input_file:
            # Batch prediction from file
            logger.info(f"Loading transactions from: {args.input_file}")
            
            # Determine file format
            if args.input_file.endswith('.csv'):
                transactions_df = pd.read_csv(args.input_file)
            elif args.input_file.endswith('.json'):
                transactions_df = pd.read_json(args.input_file)
            else:
                raise ValueError("Unsupported file format. Use CSV or JSON.")
            
            logger.info(f"Loaded {len(transactions_df)} transactions for prediction")
            
            # Make batch predictions
            results = predictor.predict_batch(transactions_df)
            
            # Log predictions
            pred_logger.log_batch_predictions(results)
            
            # Save results
            results_df = pd.DataFrame(results)
            output_path = args.output_file or "prediction_results.csv"
            results_df.to_csv(output_path, index=False)
            
            # Print summary
            fraud_count = sum(1 for r in results if r['is_fraud'])
            avg_prob = sum(r['fraud_probability'] for r in results) / len(results)
            
            print(f"\n=== BATCH PREDICTION RESULTS ===")
            print(f"Total Transactions: {len(results)}")
            print(f"Predicted Fraud: {fraud_count}")
            print(f"Fraud Rate: {fraud_count/len(results)*100:.2f}%")
            print(f"Average Fraud Probability: {avg_prob:.4f}")
            print(f"Results saved to: {output_path}")
            
        else:
            # Interactive single prediction
            print("\n=== INTERACTIVE FRAUD PREDICTION ===")
            print("Enter transaction features (or 'quit' to exit):")
            
            # Get feature names from predictor
            if predictor.preprocessor and hasattr(predictor.preprocessor, 'feature_columns'):
                feature_names = predictor.preprocessor.feature_columns
                print(f"Required features: {feature_names}")
            else:
                print("Note: Feature names not available. Use standard format.")
            
            while True:
                try:
                    user_input = input("\nEnter transaction data (JSON format) or 'quit': ")
                    
                    if user_input.lower() == 'quit':
                        break
                    
                    # Parse input
                    import json
                    transaction_data = json.loads(user_input)
                    
                    # Make prediction
                    result = predictor.predict_fraud(transaction_data)
                    
                    # Log prediction
                    pred_logger.log_prediction(result, transaction_data)
                    
                    # Display result
                    print(f"\n--- PREDICTION RESULT ---")
                    print(f"Transaction ID: {result['transaction_id']}")
                    print(f"Fraud Probability: {result['fraud_probability']:.4f}")
                    print(f"Is Fraud: {'YES' if result['is_fraud'] else 'NO'}")
                    print(f"Confidence: {result['confidence_score']:.4f}")
                    print(f"Processing Time: {result['processing_time_ms']:.2f}ms")
                    
                except json.JSONDecodeError:
                    print("Invalid JSON format. Please try again.")
                except Exception as e:
                    print(f"Prediction error: {str(e)}")
        
    except Exception as e:
        logger.error(f"Prediction pipeline failed: {str(e)}")
        raise


def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection System")
    
    # Main mode selection
    parser.add_argument('--mode', choices=['train', 'predict', 'info'], required=True,
                       help='Operation mode: train model, make predictions, or show info')
    
    # Training arguments
    parser.add_argument('--data-path', type=str,
                       help='Path to dataset (if not provided, downloads from Kaggle)')
    parser.add_argument('--feature-engineering', action='store_true',
                       help='Apply feature engineering during preprocessing')
    parser.add_argument('--hyperparameter-tuning', action='store_true',
                       help='Perform hyperparameter tuning')
    parser.add_argument('--create-plots', action='store_true',
                       help='Create visualization plots')
    parser.add_argument('--feature-analysis', action='store_true',
                       help='Perform feature importance analysis')
    
    # Prediction arguments
    parser.add_argument('--model-path', type=str,
                       help='Path to saved model (uses default if not provided)')
    parser.add_argument('--input-file', type=str,
                       help='Input file with transactions for batch prediction')
    parser.add_argument('--output-file', type=str,
                       help='Output file for prediction results')
    
    # General arguments
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        LOGGING_CONFIG['level'] = 'DEBUG'
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        if args.mode == 'train':
            train_model(args)
        elif args.mode == 'predict':
            predict_transactions(args)
        elif args.mode == 'info':
            show_system_info()
        
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        sys.exit(1)


def show_system_info():
    """Show system information and status"""
    print("\n=== CREDIT CARD FRAUD DETECTION SYSTEM ===")
    
    # Check if model exists
    if MODEL_FILE.exists():
        try:
            persistence = ModelPersistence()
            model_package = persistence.load_model_with_preprocessor()
            metadata = model_package['metadata']
            
            print(f"✓ Trained model available")
            print(f"  Model Type: {metadata.get('model_type', 'Unknown')}")
            print(f"  Version: {metadata.get('version', 'Unknown')}")
            print(f"  Test AUC: {metadata.get('test_auc', 'Unknown')}")
            print(f"  Saved: {metadata.get('saved_at', 'Unknown')}")
            
        except Exception as e:
            print(f"✗ Model file exists but cannot be loaded: {str(e)}")
    else:
        print("✗ No trained model found")
    
    # Check preprocessor
    if PREPROCESSOR_FILE.exists():
        print("✓ Preprocessor available")
    else:
        print("✗ No preprocessor found")
    
    # Show available models
    try:
        persistence = ModelPersistence()
        models_info = persistence.list_saved_models()
        
        if models_info['count'] > 0:
            print(f"\n--- AVAILABLE MODELS ({models_info['count']}) ---")
            for model in models_info['models'][:5]:  # Show top 5
                print(f"  {model['file_path']}")
                print(f"    Type: {model['model_type']}, Size: {model['file_size_mb']:.1f}MB")
        
    except Exception as e:
        print(f"Could not list models: {str(e)}")
    
    print(f"\nFor help: python main.py --help")


if __name__ == "__main__":
    main()