"""
Feature importance analysis for Credit Card Fraud Detection System
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import logging

from .exceptions import ValidationError
from config import PLOTS_DIR


class FeatureAnalyzer:
    """
    Handles feature importance analysis and visualization
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def analyze_feature_importance(self, importance_scores: Dict[str, float], 
                                 feature_names: Optional[List[str]] = None,
                                 top_n: int = 20) -> Dict[str, any]:
        """
        Analyze and rank feature importance scores
        
        Args:
            importance_scores: Dictionary of feature importance scores
            feature_names: Optional list of feature names
            top_n: Number of top features to analyze
            
        Returns:
            Dict: Analysis results including rankings and statistics
        """
        try:
            self.logger.info(f"Analyzing feature importance for {len(importance_scores)} features")
            
            # Convert to DataFrame for easier analysis
            if feature_names and len(feature_names) == len(importance_scores):
                # Map indices to actual feature names
                mapped_scores = {}
                for i, (key, score) in enumerate(importance_scores.items()):
                    if i < len(feature_names):
                        mapped_scores[feature_names[i]] = score
                    else:
                        mapped_scores[key] = score
                importance_scores = mapped_scores
            
            # Sort by importance
            sorted_features = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
            
            # Get top N features
            top_features = sorted_features[:top_n]
            
            # Calculate statistics
            importance_values = list(importance_scores.values())
            analysis_results = {
                'total_features': len(importance_scores),
                'top_features': top_features,
                'importance_stats': {
                    'mean': np.mean(importance_values),
                    'std': np.std(importance_values),
                    'min': np.min(importance_values),
                    'max': np.max(importance_values),
                    'median': np.median(importance_values)
                },
                'top_10_features': [feat[0] for feat in sorted_features[:10]],
                'top_10_scores': [feat[1] for feat in sorted_features[:10]],
                'cumulative_importance': self._calculate_cumulative_importance(sorted_features)
            }
            
            self.logger.info(f"Top 5 most important features: {[feat[0] for feat in top_features[:5]]}")
            
            return analysis_results
            
        except Exception as e:
            error_msg = f"Feature importance analysis failed: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _calculate_cumulative_importance(self, sorted_features: List[Tuple[str, float]]) -> Dict[str, float]:
        """
        Calculate cumulative importance percentages
        
        Args:
            sorted_features: List of (feature_name, importance_score) tuples
            
        Returns:
            Dict: Cumulative importance at different thresholds
        """
        total_importance = sum(score for _, score in sorted_features)
        cumulative = 0
        cumulative_dict = {}
        
        thresholds = [0.5, 0.8, 0.9, 0.95, 0.99]
        threshold_idx = 0
        
        for i, (feature, score) in enumerate(sorted_features):
            cumulative += score
            cumulative_pct = cumulative / total_importance
            
            # Check if we've reached any thresholds
            while threshold_idx < len(thresholds) and cumulative_pct >= thresholds[threshold_idx]:
                cumulative_dict[f'features_for_{int(thresholds[threshold_idx]*100)}pct'] = i + 1
                threshold_idx += 1
        
        return cumulative_dict
    
    def plot_feature_importance(self, importance_scores: Dict[str, float],
                              feature_names: Optional[List[str]] = None,
                              top_n: int = 20,
                              save_path: Optional[str] = None) -> str:
        """
        Create feature importance visualization
        
        Args:
            importance_scores: Dictionary of feature importance scores
            feature_names: Optional list of feature names
            top_n: Number of top features to plot
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            # Analyze importance first
            analysis = self.analyze_feature_importance(importance_scores, feature_names, top_n)
            
            # Create the plot
            plt.figure(figsize=(12, 8))
            
            features = analysis['top_10_features']
            scores = analysis['top_10_scores']
            
            # Create horizontal bar plot
            y_pos = np.arange(len(features))
            plt.barh(y_pos, scores, alpha=0.8, color='skyblue', edgecolor='navy')
            
            # Customize the plot
            plt.yticks(y_pos, features)
            plt.xlabel('Feature Importance Score')
            plt.title(f'Top {len(features)} Most Important Features for Fraud Detection')
            plt.gca().invert_yaxis()  # Highest importance at top
            
            # Add value labels on bars
            for i, score in enumerate(scores):
                plt.text(score + max(scores) * 0.01, i, f'{score:.4f}', 
                        va='center', fontsize=9)
            
            plt.tight_layout()
            
            # Save the plot
            if save_path is None:
                save_path = PLOTS_DIR / 'feature_importance.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Feature importance plot saved to: {save_path}")
            
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to create feature importance plot: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_feature_importance_comparison(self, model_importances: Dict[str, Dict[str, float]],
                                         feature_names: Optional[List[str]] = None,
                                         top_n: int = 15,
                                         save_path: Optional[str] = None) -> str:
        """
        Compare feature importance across multiple models
        
        Args:
            model_importances: Dictionary mapping model names to their feature importance scores
            feature_names: Optional list of feature names
            top_n: Number of top features to compare
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            self.logger.info(f"Creating feature importance comparison for {len(model_importances)} models")
            
            # Get union of top features across all models
            all_top_features = set()
            for model_name, importance_scores in model_importances.items():
                analysis = self.analyze_feature_importance(importance_scores, feature_names, top_n)
                all_top_features.update(analysis['top_10_features'][:top_n])
            
            # Limit to top_n features
            all_top_features = list(all_top_features)[:top_n]
            
            # Create comparison DataFrame
            comparison_data = {}
            for model_name, importance_scores in model_importances.items():
                model_scores = []
                for feature in all_top_features:
                    # Find the score for this feature
                    score = 0
                    if feature_names:
                        # Map feature name back to index
                        try:
                            feature_idx = feature_names.index(feature)
                            feature_key = f'feature_{feature_idx}'
                            score = importance_scores.get(feature_key, 0)
                        except ValueError:
                            score = importance_scores.get(feature, 0)
                    else:
                        score = importance_scores.get(feature, 0)
                    
                    model_scores.append(score)
                
                comparison_data[model_name] = model_scores
            
            # Create the plot
            df_comparison = pd.DataFrame(comparison_data, index=all_top_features)
            
            plt.figure(figsize=(14, 8))
            
            # Create grouped bar plot
            ax = df_comparison.plot(kind='bar', width=0.8, alpha=0.8)
            
            plt.title('Feature Importance Comparison Across Models')
            plt.xlabel('Features')
            plt.ylabel('Importance Score')
            plt.xticks(rotation=45, ha='right')
            plt.legend(title='Models', bbox_to_anchor=(1.05, 1), loc='upper left')
            
            plt.tight_layout()
            
            # Save the plot
            if save_path is None:
                save_path = PLOTS_DIR / 'feature_importance_comparison.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Feature importance comparison plot saved to: {save_path}")
            
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to create feature importance comparison plot: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def get_feature_insights(self, importance_scores: Dict[str, float],
                           feature_names: Optional[List[str]] = None) -> Dict[str, any]:
        """
        Generate insights about feature importance patterns
        
        Args:
            importance_scores: Dictionary of feature importance scores
            feature_names: Optional list of feature names
            
        Returns:
            Dict: Feature insights and patterns
        """
        try:
            analysis = self.analyze_feature_importance(importance_scores, feature_names)
            
            insights = {
                'key_findings': [],
                'feature_categories': {},
                'recommendations': []
            }
            
            # Analyze feature patterns
            top_features = analysis['top_10_features']
            
            # Count feature types
            v_features = [f for f in top_features if f.startswith('V')]
            amount_features = [f for f in top_features if 'Amount' in f]
            time_features = [f for f in top_features if 'Time' in f]
            
            insights['feature_categories'] = {
                'pca_features': len(v_features),
                'amount_features': len(amount_features),
                'time_features': len(time_features),
                'other_features': len(top_features) - len(v_features) - len(amount_features) - len(time_features)
            }
            
            # Generate insights
            if len(v_features) > 7:
                insights['key_findings'].append("PCA-transformed features (V1-V28) dominate the top predictors")
            
            if any('Amount' in f for f in top_features[:3]):
                insights['key_findings'].append("Transaction amount is among the top 3 most important features")
            
            if any('Time' in f for f in top_features[:5]):
                insights['key_findings'].append("Time-based features are highly predictive of fraud")
            
            # Calculate feature concentration
            cumulative = analysis['cumulative_importance']
            if 'features_for_80pct' in cumulative and cumulative['features_for_80pct'] <= 10:
                insights['key_findings'].append(f"Only {cumulative['features_for_80pct']} features explain 80% of the model's decisions")
            
            # Generate recommendations
            if insights['feature_categories']['amount_features'] > 0:
                insights['recommendations'].append("Consider additional amount-based feature engineering")
            
            if insights['feature_categories']['time_features'] > 0:
                insights['recommendations'].append("Time patterns are important - consider more temporal features")
            
            if len(insights['key_findings']) == 0:
                insights['key_findings'].append("Feature importance is relatively evenly distributed")
            
            return insights
            
        except Exception as e:
            error_msg = f"Failed to generate feature insights: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e