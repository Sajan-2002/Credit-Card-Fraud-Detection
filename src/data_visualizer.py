"""
Data visualization and analysis for Credit Card Fraud Detection System
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import logging

from .exceptions import ValidationError
from config import PLOTS_DIR


class DataVisualizer:
    """
    Handles data visualization and exploratory data analysis
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
    def plot_class_distribution(self, df: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot distribution of fraudulent vs legitimate transactions
        
        Args:
            df: Dataset with 'Class' column
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            if 'Class' not in df.columns:
                raise ValidationError("Dataset must contain 'Class' column")
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Count plot
            class_counts = df['Class'].value_counts()
            ax1.bar(['Legitimate', 'Fraud'], class_counts.values, 
                   color=['skyblue', 'salmon'], alpha=0.8)
            ax1.set_title('Transaction Count by Class')
            ax1.set_ylabel('Number of Transactions')
            
            # Add count labels on bars
            for i, count in enumerate(class_counts.values):
                ax1.text(i, count + max(class_counts.values) * 0.01, 
                        f'{count:,}', ha='center', va='bottom')
            
            # Pie chart
            labels = ['Legitimate', 'Fraud']
            colors = ['skyblue', 'salmon']
            wedges, texts, autotexts = ax2.pie(class_counts.values, labels=labels, 
                                              colors=colors, autopct='%1.2f%%', 
                                              startangle=90)
            ax2.set_title('Transaction Distribution by Class')
            
            # Add fraud rate information
            fraud_rate = (df['Class'] == 1).mean() * 100
            fig.suptitle(f'Class Distribution (Fraud Rate: {fraud_rate:.3f}%)', fontsize=16)
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / 'class_distribution.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Class distribution plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot class distribution: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_amount_distribution(self, df: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot transaction amount distributions for fraud vs legitimate transactions
        
        Args:
            df: Dataset with 'Amount' and 'Class' columns
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            required_cols = ['Amount', 'Class']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValidationError(f"Missing required columns: {missing_cols}")
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Separate fraud and legitimate transactions
            fraud_amounts = df[df['Class'] == 1]['Amount']
            legit_amounts = df[df['Class'] == 0]['Amount']
            
            # 1. Histogram comparison
            axes[0, 0].hist(legit_amounts, bins=50, alpha=0.7, label='Legitimate', 
                           color='skyblue', density=True)
            axes[0, 0].hist(fraud_amounts, bins=50, alpha=0.7, label='Fraud', 
                           color='salmon', density=True)
            axes[0, 0].set_xlabel('Transaction Amount')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].set_title('Amount Distribution by Class')
            axes[0, 0].legend()
            axes[0, 0].set_xlim(0, np.percentile(df['Amount'], 95))  # Remove extreme outliers
            
            # 2. Box plot comparison
            df_plot = df[df['Amount'] <= np.percentile(df['Amount'], 95)]  # Remove outliers
            sns.boxplot(data=df_plot, x='Class', y='Amount', ax=axes[0, 1])
            axes[0, 1].set_xticklabels(['Legitimate', 'Fraud'])
            axes[0, 1].set_title('Amount Distribution Box Plot')
            
            # 3. Log scale histogram
            # Add small constant to handle zero amounts
            log_amounts = np.log1p(df['Amount'])
            fraud_log = log_amounts[df['Class'] == 1]
            legit_log = log_amounts[df['Class'] == 0]
            
            axes[1, 0].hist(legit_log, bins=50, alpha=0.7, label='Legitimate', 
                           color='skyblue', density=True)
            axes[1, 0].hist(fraud_log, bins=50, alpha=0.7, label='Fraud', 
                           color='salmon', density=True)
            axes[1, 0].set_xlabel('Log(Amount + 1)')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].set_title('Log-Scale Amount Distribution')
            axes[1, 0].legend()
            
            # 4. Statistics comparison
            stats_data = {
                'Metric': ['Count', 'Mean', 'Median', 'Std', 'Min', 'Max'],
                'Legitimate': [
                    len(legit_amounts),
                    legit_amounts.mean(),
                    legit_amounts.median(),
                    legit_amounts.std(),
                    legit_amounts.min(),
                    legit_amounts.max()
                ],
                'Fraud': [
                    len(fraud_amounts),
                    fraud_amounts.mean(),
                    fraud_amounts.median(),
                    fraud_amounts.std(),
                    fraud_amounts.min(),
                    fraud_amounts.max()
                ]
            }
            
            stats_df = pd.DataFrame(stats_data)
            axes[1, 1].axis('tight')
            axes[1, 1].axis('off')
            table = axes[1, 1].table(cellText=[[f'{val:.2f}' if isinstance(val, float) else f'{val:,}' 
                                              for val in row[1:]] for row in stats_df.values],
                                    rowLabels=stats_df['Metric'],
                                    colLabels=['Legitimate', 'Fraud'],
                                    cellLoc='center',
                                    loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            axes[1, 1].set_title('Amount Statistics Comparison')
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / 'amount_distribution.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Amount distribution plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot amount distribution: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_time_patterns(self, df: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot time-based patterns in fraud transactions
        
        Args:
            df: Dataset with 'Time' and 'Class' columns
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            required_cols = ['Time', 'Class']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValidationError(f"Missing required columns: {missing_cols}")
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Convert time to hours
            df_copy = df.copy()
            df_copy['Time_hours'] = df_copy['Time'] / 3600
            df_copy['Time_of_day'] = df_copy['Time_hours'] % 24
            
            # 1. Fraud rate by hour of day
            hourly_fraud = df_copy.groupby(df_copy['Time_of_day'].astype(int)).agg({
                'Class': ['count', 'sum', 'mean']
            }).round(4)
            hourly_fraud.columns = ['Total_Transactions', 'Fraud_Count', 'Fraud_Rate']
            
            axes[0, 0].bar(hourly_fraud.index, hourly_fraud['Fraud_Rate'], 
                          alpha=0.7, color='coral')
            axes[0, 0].set_xlabel('Hour of Day')
            axes[0, 0].set_ylabel('Fraud Rate')
            axes[0, 0].set_title('Fraud Rate by Hour of Day')
            axes[0, 0].set_xticks(range(0, 24, 2))
            
            # 2. Transaction volume by hour
            axes[0, 1].bar(hourly_fraud.index, hourly_fraud['Total_Transactions'], 
                          alpha=0.7, color='skyblue')
            axes[0, 1].set_xlabel('Hour of Day')
            axes[0, 1].set_ylabel('Number of Transactions')
            axes[0, 1].set_title('Transaction Volume by Hour of Day')
            axes[0, 1].set_xticks(range(0, 24, 2))
            
            # 3. Time distribution comparison
            fraud_times = df_copy[df_copy['Class'] == 1]['Time_of_day']
            legit_times = df_copy[df_copy['Class'] == 0]['Time_of_day']
            
            axes[1, 0].hist(legit_times, bins=24, alpha=0.7, label='Legitimate', 
                           color='skyblue', density=True)
            axes[1, 0].hist(fraud_times, bins=24, alpha=0.7, label='Fraud', 
                           color='salmon', density=True)
            axes[1, 0].set_xlabel('Hour of Day')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].set_title('Time Distribution by Class')
            axes[1, 0].legend()
            
            # 4. Cumulative fraud over time
            df_sorted = df_copy.sort_values('Time')
            df_sorted['Cumulative_Fraud'] = df_sorted['Class'].cumsum()
            df_sorted['Cumulative_Total'] = range(1, len(df_sorted) + 1)
            df_sorted['Cumulative_Fraud_Rate'] = df_sorted['Cumulative_Fraud'] / df_sorted['Cumulative_Total']
            
            # Sample for plotting (to avoid overcrowding)
            sample_size = min(10000, len(df_sorted))
            sample_indices = np.linspace(0, len(df_sorted) - 1, sample_size, dtype=int)
            sample_df = df_sorted.iloc[sample_indices]
            
            axes[1, 1].plot(sample_df['Time_hours'], sample_df['Cumulative_Fraud_Rate'], 
                           color='red', alpha=0.7)
            axes[1, 1].set_xlabel('Time (hours)')
            axes[1, 1].set_ylabel('Cumulative Fraud Rate')
            axes[1, 1].set_title('Cumulative Fraud Rate Over Time')
            
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / 'time_patterns.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            self.logger.info(f"Time patterns plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot time patterns: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def plot_correlation_matrix(self, df: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Plot correlation matrix for feature relationships
        
        Args:
            df: Dataset to analyze
            save_path: Optional path to save the plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            # Select only numeric columns
            numeric_df = df.select_dtypes(include=[np.number])
            
            if numeric_df.empty:
                raise ValidationError("No numeric columns found for correlation analysis")
            
            # Calculate correlation matrix
            correlation_matrix = numeric_df.corr()
            
            # Create the plot
            plt.figure(figsize=(12, 10))
            
            # Create mask for upper triangle (optional, for cleaner look)
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            
            # Generate heatmap
            sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='coolwarm', 
                       center=0, square=True, linewidths=0.5, cbar_kws={"shrink": .8})
            
            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            
            if save_path is None:
                save_path = PLOTS_DIR / 'correlation_matrix.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Also create a focused correlation with Class if it exists
            if 'Class' in correlation_matrix.columns:
                self._plot_class_correlations(correlation_matrix)
            
            self.logger.info(f"Correlation matrix plot saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            error_msg = f"Failed to plot correlation matrix: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _plot_class_correlations(self, correlation_matrix: pd.DataFrame) -> str:
        """
        Plot correlations with the Class variable specifically
        
        Args:
            correlation_matrix: Computed correlation matrix
            
        Returns:
            str: Path to saved plot
        """
        try:
            # Get correlations with Class column
            class_correlations = correlation_matrix['Class'].drop('Class').sort_values(key=abs, ascending=False)
            
            # Plot top correlations
            top_n = min(20, len(class_correlations))
            top_correlations = class_correlations.head(top_n)
            
            plt.figure(figsize=(10, 8))
            
            colors = ['red' if x < 0 else 'blue' for x in top_correlations.values]
            bars = plt.barh(range(len(top_correlations)), top_correlations.values, color=colors, alpha=0.7)
            
            plt.yticks(range(len(top_correlations)), top_correlations.index)
            plt.xlabel('Correlation with Fraud Class')
            plt.title(f'Top {top_n} Feature Correlations with Fraud Class')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            
            # Add value labels
            for i, (bar, value) in enumerate(zip(bars, top_correlations.values)):
                plt.text(value + (0.01 if value >= 0 else -0.01), i, f'{value:.3f}', 
                        va='center', ha='left' if value >= 0 else 'right')
            
            plt.tight_layout()
            
            save_path = PLOTS_DIR / 'class_correlations.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(save_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to plot class correlations: {str(e)}")
            return ""
    
    def create_eda_summary(self, df: pd.DataFrame, save_path: Optional[str] = None) -> str:
        """
        Create comprehensive EDA summary with multiple visualizations
        
        Args:
            df: Dataset to analyze
            save_path: Optional path to save the summary plot
            
        Returns:
            str: Path to saved plot
        """
        try:
            self.logger.info("Creating comprehensive EDA summary")
            
            # Create individual plots
            class_dist_path = self.plot_class_distribution(df)
            amount_dist_path = self.plot_amount_distribution(df)
            time_patterns_path = self.plot_time_patterns(df)
            correlation_path = self.plot_correlation_matrix(df)
            
            # Create summary statistics
            summary_stats = self._generate_summary_statistics(df)
            
            # Save summary statistics to text file
            if save_path is None:
                stats_path = PLOTS_DIR / 'eda_summary_stats.txt'
            else:
                stats_path = Path(save_path).with_suffix('.txt')
            
            with open(stats_path, 'w') as f:
                f.write("=== EXPLORATORY DATA ANALYSIS SUMMARY ===\n\n")
                f.write(f"Dataset Shape: {df.shape}\n")
                f.write(f"Total Transactions: {len(df):,}\n")
                if 'Class' in df.columns:
                    fraud_count = df['Class'].sum()
                    fraud_rate = df['Class'].mean() * 100
                    f.write(f"Fraud Transactions: {fraud_count:,}\n")
                    f.write(f"Fraud Rate: {fraud_rate:.4f}%\n")
                f.write(f"Missing Values: {df.isnull().sum().sum()}\n\n")
                
                f.write("GENERATED VISUALIZATIONS:\n")
                f.write(f"- Class Distribution: {class_dist_path}\n")
                f.write(f"- Amount Distribution: {amount_dist_path}\n")
                f.write(f"- Time Patterns: {time_patterns_path}\n")
                f.write(f"- Correlation Matrix: {correlation_path}\n\n")
                
                f.write("SUMMARY STATISTICS:\n")
                for key, value in summary_stats.items():
                    f.write(f"{key}: {value}\n")
            
            self.logger.info(f"EDA summary completed. Statistics saved to: {stats_path}")
            
            return str(stats_path)
            
        except Exception as e:
            error_msg = f"Failed to create EDA summary: {str(e)}"
            self.logger.error(error_msg)
            raise ValidationError(error_msg) from e
    
    def _generate_summary_statistics(self, df: pd.DataFrame) -> Dict[str, any]:
        """Generate summary statistics for the dataset"""
        try:
            stats = {
                'Dataset Shape': f"{df.shape[0]} rows × {df.shape[1]} columns",
                'Memory Usage (MB)': f"{df.memory_usage(deep=True).sum() / (1024**2):.2f}",
                'Numeric Columns': len(df.select_dtypes(include=[np.number]).columns),
                'Categorical Columns': len(df.select_dtypes(include=['object']).columns),
                'Missing Values': df.isnull().sum().sum(),
                'Duplicate Rows': df.duplicated().sum()
            }
            
            if 'Class' in df.columns:
                stats['Fraud Rate (%)'] = f"{df['Class'].mean() * 100:.4f}"
                stats['Class Balance Ratio'] = f"1:{(df['Class'] == 0).sum() / df['Class'].sum():.1f}"
            
            if 'Amount' in df.columns:
                stats['Amount Range'] = f"${df['Amount'].min():.2f} - ${df['Amount'].max():.2f}"
                stats['Average Amount'] = f"${df['Amount'].mean():.2f}"
            
            if 'Time' in df.columns:
                stats['Time Range (hours)'] = f"{df['Time'].min() / 3600:.1f} - {df['Time'].max() / 3600:.1f}"
            
            return stats
            
        except Exception as e:
            self.logger.warning(f"Failed to generate summary statistics: {str(e)}")
            return {}