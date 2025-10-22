"""
Model evaluation functionality for Credit Card Fraud Detection System
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score
from typing import Dict, Any, Optional, Tuple
import logging

from .exceptions import ValidationError
from config import EVALUATION_PARAMS, PLOTS_DIR


class ModelEvaluator:
    """
    Handles comprehensive model evaluation and performance metrics
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def evaluate_model(self, model: Any, X_test: np.ndarray, y_test: np.ndarray,
                      threshold: float = 0.5) -> Dict[str, Any]:
        """
        Evaluate model performance with comprehensive metrics
        
        Args:
            model: Trained model to evaluate
            X_test: Test features
            y_test: Test labels
            threshold: Classification threshold
            
        Returns:
            Dict: Comprehensive evaluation metrics
        """
        try:
            self.logger.info("Starting comprehensive model evaluation")
            
            # Make predictions
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            # Calculate basic metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc_roc = roc_auc_score(y_test, y_pred_proba)
            
            # Calculate additional metrics
            avg_precision = average_precision_score(y_test, y_pred_proba)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()
            
            # Calculate derived metrics
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
            
            # Compile results
            evaluation_results = {
                'basic_metrics': {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc_roc': auc_roc,
                    'average_precision': avg_precision
                },
                'confusion_matrix': {
                    'matrix': cm,
                    'true_negatives': int(tn),
                    'false_positives': int(fp),
                    'false_negatives': int(fn),
                    'true_positives': int(tp)
                },
                'derived_metrics': {
                    'specificity': specificity,
                    'negative_predictive_value': npv,
                    'false_positive_rate': fpr,
                    'false_negative_rate': fnr
                },
                'threshold_used': threshold,
                'predictions': {
                    'probabilities': y_pred_proba,
                    'binary_predictions': y_pred
                },
                'meets_requirements': auc_roc >= EVALUATION_PARAMS['min_auc_score']
            }
            
            # Generate classification report
            class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            evaluation_results['classification_report'] = class_report
            
            self.logger.info(f"Model evaluation completed - AUC: {auc_roc:.4f}, F1: {f1:.4f}")
            
            return evaluation_results
            
        except Exception as e:
            error_msg = f"Model evaluation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def optimize_threshold(self, y_true: np.ndarray, y_pred_proba: np.ndarray,
                          metric: str = 'f1') -> Tuple[float, float]:
        """
        Find optimal classification threshold based on specified metric
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            metric: Metric to optimize ('f1', 'precision', 'recall', 'accuracy')
            
        Returns:
            Tuple: (optimal_threshold, best_score)
        """
        try:
            self.logger.info(f"Optimizing threshold based on {metric}")
            
            thresholds = np.arange(0.1, 1.0, 0.01)
            scores = []
            
            for threshold in thresholds:
                y_pred = (y_pred_proba >= threshold).astype(int)
                
                if metric == 'f1':
                    score = f1_score(y_true, y_pred, zero_division=0)
                elif metric == 'precision':
                    score = precision_score(y_true, y_pred, zero_division=0)
                elif metric == 'recall':
                    score = recall_score(y_true, y_pred, zero_division=0)
                elif metric == 'accuracy':
                    score = accuracy_score(y_true, y_pred)
                else:
                    raise ValidationError(f"Unsupported metric: {metric}")
                
                scores.append(score)
            
            # Find best threshold
            best_idx = np.argmax(scores)
            optimal_threshold = thresholds[best_idx]
            best_score = scores[best_idx]
            
            self.logger.info(f"Optimal threshold: {optimal_threshold:.3f} with {metric}: {best_score:.4f}")
            
            return optimal_threshold, best_score
            
        except Exception as e:
            error_msg = f"Threshold optimization failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def cross_validate_model(self, model: Any, X: np.ndarray, y: np.ndarray,
                           cv_folds: Optional[int] = None) -> Dict[str, Any]:
        """
        Perform cross-validation evaluation
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            cv_folds: Number of CV folds
            
        Returns:
            Dict: Cross-validation results
        """
        try:
            cv_folds = cv_folds or EVALUATION_PARAMS['cv_folds']
            scoring_metrics = EVALUATION_PARAMS['scoring_metrics']
            
            self.logger.info(f"Performing {cv_folds}-fold cross-validation")
            
            cv_results = {}
            
            for metric in scoring_metrics:
                scores = cross_val_score(model, X, y, cv=cv_folds, scoring=metric)
                cv_results[metric] = {
                    'scores': scores,
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'min': scores.min(),
                    'max': scores.max()
                }
                
                self.logger.info(f"{metric}: {scores.mean():.4f} ± {scores.std():.4f}")
            
            return cv_results
            
        except Exception as e:
            error_msg = f"Cross-validation failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def generate_evaluation_report(self, evaluation_results: Dict[str, Any],
                                 model_name: str = "Model") -> str:
        """
        Generate a comprehensive evaluation report
        
        Args:
            evaluation_results: Results from evaluate_model
            model_name: Name of the model
            
        Returns:
            str: Formatted evaluation report
        """
        try:
            basic_metrics = evaluation_results['basic_metrics']
            cm_data = evaluation_results['confusion_matrix']
            derived_metrics = evaluation_results['derived_metrics']
            
            report = f"""
=== {model_name} Evaluation Report ===

PERFORMANCE METRICS:
- Accuracy:     {basic_metrics['accuracy']:.4f}
- Precision:    {basic_metrics['precision']:.4f}
- Recall:       {basic_metrics['recall']:.4f}
- F1-Score:     {basic_metrics['f1_score']:.4f}
- AUC-ROC:      {basic_metrics['auc_roc']:.4f}
- Avg Precision: {basic_metrics['average_precision']:.4f}

CONFUSION MATRIX:
                 Predicted
                 Legit  Fraud
Actual Legit     {cm_data['true_negatives']:5d}  {cm_data['false_positives']:5d}
       Fraud     {cm_data['false_negatives']:5d}  {cm_data['true_positives']:5d}

ADDITIONAL METRICS:
- Specificity:   {derived_metrics['specificity']:.4f}
- NPV:          {derived_metrics['negative_predictive_value']:.4f}
- FPR:          {derived_metrics['false_positive_rate']:.4f}
- FNR:          {derived_metrics['false_negative_rate']:.4f}

THRESHOLD: {evaluation_results['threshold_used']:.3f}
MEETS MIN AUC REQUIREMENT: {evaluation_results['meets_requirements']}
"""
            
            return report
            
        except Exception as e:
            error_msg = f"Failed to generate evaluation report: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             model_name: str = "Model",
                             save_path: Optional[str] = None) -> str:
        """
        Plot confusion matrix heatmap
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            cm = confusion_matrix(y_true, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Legitimate', 'Fraud'],
                       yticklabels=['Legitimate', 'Fraud'])
            
            plt.title(f'Confusion Matrix - {model_name}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            
            # Add percentage annotations
            total = cm.sum()
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j + 0.5, i + 0.7, f'({cm[i,j]/total:.1%})',
                            ha='center', va='center', fontsize=10, color='red')
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Confusion matrix plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot confusion matrix: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_roc_curve(self, y_true: np.ndarray, y_scores: np.ndarray,
                      model_name: str = "Model",
                      save_path: Optional[str] = None) -> str:
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_scores: Predicted probabilities
            model_name: Name of the model
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_scores)
            auc_score = roc_auc_score(y_true, y_scores)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.4f})')
            plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
            
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / f'roc_curve_{model_name.lower().replace(" ", "_")}.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"ROC curve plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot ROC curve: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_scores: np.ndarray,
                                   model_name: str = "Model",
                                   save_path: Optional[str] = None) -> str:
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: True labels
            y_scores: Predicted probabilities
            model_name: Name of the model
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
            avg_precision = average_precision_score(y_true, y_scores)
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, linewidth=2, 
                    label=f'{model_name} (AP = {avg_precision:.4f})')
            
            # Baseline (random classifier)
            baseline = y_true.sum() / len(y_true)
            plt.axhline(y=baseline, color='k', linestyle='--', linewidth=1,
                       label=f'Random Classifier (AP = {baseline:.4f})')
            
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Precision-Recall Curve - {model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / f'pr_curve_{model_name.lower().replace(" ", "_")}.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Precision-Recall curve plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot Precision-Recall curve: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_model_comparison(self, model_results: Dict[str, Dict[str, Any]],
                            save_path: Optional[str] = None) -> str:
        """
        Create model comparison visualization
        
        Args:
            model_results: Dictionary mapping model names to their evaluation results
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
            model_names = list(model_results.keys())
            
            # Prepare data for plotting
            data = []
            for model_name in model_names:
                for metric in metrics:
                    value = model_results[model_name]['basic_metrics'][metric]
                    data.append({
                        'Model': model_name,
                        'Metric': metric.replace('_', ' ').title(),
                        'Score': value
                    })
            
            df = pd.DataFrame(data)
            
            # Create the plot
            plt.figure(figsize=(12, 8))
            
            # Create grouped bar plot
            ax = sns.barplot(data=df, x='Metric', y='Score', hue='Model', alpha=0.8)
            
            plt.title('Model Performance Comparison')
            plt.ylabel('Score')
            plt.xlabel('Metrics')
            plt.xticks(rotation=45)
            plt.legend(title='Models', bbox_to_anchor=(1.05, 1), loc='upper left')
            
            # Add value labels on bars
            for container in ax.containers:
                ax.bar_label(container, fmt='%.3f', fontsize=8)
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / 'model_comparison.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Model comparison plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to create model comparison plot: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def compare_models(self, model_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compare multiple model evaluation results
        
        Args:
            model_results: Dictionary mapping model names to their evaluation results
            
        Returns:
            Dict: Model comparison summary
        """
        try:
            self.logger.info(f"Comparing {len(model_results)} models")
            
            comparison = {
                'model_count': len(model_results),
                'metrics_comparison': {},
                'rankings': {},
                'best_models': {}
            }
            
            # Extract metrics for comparison
            metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
            
            for metric in metrics_to_compare:
                metric_values = {}
                for model_name, results in model_results.items():
                    metric_values[model_name] = results['basic_metrics'][metric]
                
                comparison['metrics_comparison'][metric] = metric_values
                
                # Rank models by this metric
                ranked_models = sorted(metric_values.items(), key=lambda x: x[1], reverse=True)
                comparison['rankings'][metric] = ranked_models
                comparison['best_models'][metric] = ranked_models[0][0]
            
            # Overall best model (based on AUC-ROC)
            comparison['overall_best'] = comparison['best_models']['auc_roc']
            
            return comparison
            
        except Exception as e:
            error_msg = f"Model comparison failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e