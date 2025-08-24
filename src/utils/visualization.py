"""
MLB Betting Visualization Module

This module provides comprehensive visualization tools for MLB betting analysis,
including model performance plots, betting simulation charts, and feature importance visualizations.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set default style
plt.style.use('default')
sns.set_palette("husl")


class MLBVisualizationSuite:
    """
    A comprehensive visualization suite for MLB betting analysis.
    
    This class provides methods for creating various types of plots and charts
    to analyze model performance, betting strategies, and feature importance.
    """
    
    def __init__(self, figsize_default=(12, 8)):
        """Initialize the visualization suite."""
        self.figsize_default = figsize_default
        self.color_palette = sns.color_palette("husl", 10)
        
    def plot_confusion_matrix(self, y_true, y_pred, title="Confusion Matrix", 
                            class_names=None, figsize=None):
        """
        Plot confusion matrix with enhanced styling.
        
        Parameters:
            y_true: True labels
            y_pred: Predicted labels
            title: Plot title
            class_names: Names for classes
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = (8, 6)
        
        if class_names is None:
            class_names = ['Away Win', 'Home Win']
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Count'})
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, feature_importance_df, top_n=20, 
                              title="Feature Importance", figsize=None):
        """
        Plot feature importance with color coding for positive/negative coefficients.
        
        Parameters:
            feature_importance_df: DataFrame with feature importance
            top_n: Number of top features to display
            title: Plot title
            figsize: Figure size tuple
        """
        if figsize is None:
            figsize = (12, 8)
        
        top_features = feature_importance_df.head(top_n)
        colors = ['red' if coef < 0 else 'blue' for coef in top_features['coefficient']]
        
        plt.figure(figsize=figsize)
        bars = plt.barh(range(len(top_features)), top_features['coefficient'], color=colors, alpha=0.7)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Coefficient Value', fontsize=12)
        plt.title(f'{title} (Top {top_n})\nRed=Negative Impact, Blue=Positive Impact', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, top_features['coefficient'])):
            plt.text(value + (0.01 if value > 0 else -0.01), i, f'{value:.3f}', 
                    ha='left' if value > 0 else 'right', va='center', fontsize=9)
        
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_prediction_confidence_distribution(self, y_proba, title="Prediction Confidence Distribution"):
        """
        Plot the distribution of prediction confidences.
        
        Parameters:
            y_proba: Array of prediction probabilities
            title: Plot title
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Histogram of probabilities
        ax1.hist(y_proba, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(0.5, color='red', linestyle='--', label='Decision Boundary')
        ax1.axvline(y_proba.mean(), color='green', linestyle='-', label=f'Mean: {y_proba.mean():.3f}')
        ax1.set_xlabel('Prediction Probability')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Distribution of Home Win Probabilities')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Confidence levels
        confidence_levels = []
        labels = []
        
        high_conf_home = sum(1 for p in y_proba if p > 0.7)
        high_conf_away = sum(1 for p in y_proba if p < 0.3)
        medium_conf = sum(1 for p in y_proba if 0.3 <= p <= 0.7)
        
        confidence_levels = [high_conf_home, medium_conf, high_conf_away]
        labels = ['High Conf\n(Home)', 'Medium Conf', 'High Conf\n(Away)']
        colors = ['blue', 'gray', 'red']
        
        wedges, texts, autotexts = ax2.pie(confidence_levels, labels=labels, colors=colors, 
                                          autopct='%1.1f%%', startangle=90)
        ax2.set_title('Confidence Level Distribution')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def plot_betting_simulation_results(self, simulation_results, bet_amount=100, 
                                      title="Betting Simulation Analysis"):
        """
        Create comprehensive betting simulation visualization.
        
        Parameters:
            simulation_results: Dictionary of simulation results by threshold
            bet_amount: Betting amount per game
            title: Main title for the plot
        """
        if not simulation_results:
            print("No simulation results to plot.")
            return
        
        # Extract data for plotting
        thresholds = list(simulation_results.keys())
        roi_values = [simulation_results[t]['roi'] for t in thresholds]
        bet_counts = [simulation_results[t]['total_bets'] for t in thresholds]
        win_rates = [simulation_results[t]['win_rate'] for t in thresholds]
        profits = [simulation_results[t]['total_profit'] for t in thresholds]
        
        # Find best threshold
        best_threshold = max(simulation_results.keys(), 
                           key=lambda x: simulation_results[x]['roi'])
        best_results = simulation_results[best_threshold]
        
        # Create subplot layout
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # ROI vs Threshold
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(thresholds, roi_values, 'bo-', linewidth=2, markersize=8)
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.7)
        ax1.axvline(x=best_threshold, color='g', linestyle=':', alpha=0.7, 
                   label=f'Best: {best_threshold:.2f}')
        ax1.set_xlabel('Confidence Threshold')
        ax1.set_ylabel('ROI (%)')
        ax1.set_title('ROI vs Confidence Threshold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Bet Volume vs Threshold
        ax2 = fig.add_subplot(gs[0, 1])
        bars = ax2.bar(thresholds, bet_counts, alpha=0.7, color='green')
        ax2.set_xlabel('Confidence Threshold')
        ax2.set_ylabel('Number of Bets')
        ax2.set_title('Betting Volume vs Threshold')
        ax2.grid(True, alpha=0.3)
        
        # Highlight best threshold
        best_idx = thresholds.index(best_threshold)
        bars[best_idx].set_color('orange')
        
        # Win Rate vs Threshold
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(thresholds, win_rates, 'ro-', linewidth=2, markersize=8)
        ax3.axhline(y=50, color='gray', linestyle='--', alpha=0.7, label='Break-even')
        ax3.axvline(x=best_threshold, color='g', linestyle=':', alpha=0.7)
        ax3.set_xlabel('Confidence Threshold')
        ax3.set_ylabel('Win Rate (%)')
        ax3.set_title('Win Rate vs Threshold')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # Cumulative Profit for Best Threshold
        if best_results['bet_history']:
            ax4 = fig.add_subplot(gs[1, :2])
            cumulative_profit = np.cumsum(best_results['bet_history'])
            ax4.plot(range(1, len(cumulative_profit) + 1), cumulative_profit, 
                    'purple', linewidth=2)
            ax4.axhline(y=0, color='r', linestyle='--', alpha=0.7)
            ax4.fill_between(range(1, len(cumulative_profit) + 1), cumulative_profit, 
                           0, alpha=0.3, color='purple')
            ax4.set_xlabel('Bet Number')
            ax4.set_ylabel('Cumulative Profit ($)')
            ax4.set_title(f'Cumulative Profit - Best Strategy (Threshold: {best_threshold:.2f})')
            ax4.grid(True, alpha=0.3)
        
        # Profit Distribution
        ax5 = fig.add_subplot(gs[1, 2])
        profit_data = best_results['bet_history'] if best_results['bet_history'] else [0]
        ax5.hist(profit_data, bins=min(20, len(profit_data)), alpha=0.7, 
                color='gold', edgecolor='black')
        ax5.axvline(x=0, color='red', linestyle='--', alpha=0.7)
        ax5.set_xlabel('Profit per Bet ($)')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Profit Distribution (Best Strategy)')
        ax5.grid(True, alpha=0.3)
        
        # Strategy Comparison Table
        ax6 = fig.add_subplot(gs[2, :])
        ax6.axis('tight')
        ax6.axis('off')
        
        # Create summary table
        table_data = []
        for threshold in thresholds:
            results = simulation_results[threshold]
            table_data.append([
                f"{threshold:.2f}",
                f"{results['total_bets']}",
                f"{results['win_rate']:.1f}%",
                f"${results['total_profit']:.2f}",
                f"{results['roi']:.2f}%"
            ])
        
        headers = ['Threshold', 'Bets', 'Win Rate', 'Profit', 'ROI']
        table = ax6.table(cellText=table_data, colLabels=headers, 
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)
        
        # Highlight best row
        best_row = thresholds.index(best_threshold) + 1
        for col in range(len(headers)):
            table[(best_row, col)].set_facecolor('#90EE90')
        
        ax6.set_title('Strategy Comparison Summary', fontsize=12, fontweight='bold', pad=20)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.show()
    
    def plot_feature_category_analysis(self, category_analysis, title="Feature Category Importance"):
        """
        Plot feature importance by category (rolling, season, pitcher stats).
        
        Parameters:
            category_analysis: Dictionary with category analysis data
            title: Plot title
        """
        categories = []
        importances = []
        counts = []
        
        for category, data in category_analysis.items():
            if 'avg_importance' in data and not pd.isna(data['avg_importance']):
                categories.append(category.replace('_', ' ').title())
                importances.append(data['avg_importance'])
                counts.append(data['count'])
        
        if not categories:
            print("No valid category data to plot.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Average importance by category
        bars1 = ax1.bar(categories, importances, alpha=0.7, color=self.color_palette[:len(categories)])
        ax1.set_ylabel('Average Importance')
        ax1.set_title('Average Feature Importance by Category')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars1, importances):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Feature count by category
        bars2 = ax2.bar(categories, counts, alpha=0.7, color=self.color_palette[:len(categories)])
        ax2.set_ylabel('Number of Features')
        ax2.set_title('Feature Count by Category')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars2, counts):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    str(value), ha='center', va='bottom')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def plot_model_performance_comparison(self, performance_metrics, title="Model Performance Overview"):
        """
        Create a comprehensive model performance comparison plot.
        
        Parameters:
            performance_metrics: Dictionary with model performance data
            title: Plot title
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy comparison
        accuracy_data = performance_metrics['model_accuracy']
        accuracies = [accuracy_data['baseline_accuracy'], 
                     accuracy_data['train_accuracy'], 
                     accuracy_data['test_accuracy']]
        labels = ['Baseline', 'Train', 'Test']
        colors = ['gray', 'blue', 'green']
        
        bars1 = ax1.bar(labels, accuracies, color=colors, alpha=0.7)
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_ylim(0, 1)
        
        # Add value labels
        for bar, value in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Classification metrics heatmap
        if 'classification_metrics' in performance_metrics:
            class_metrics = performance_metrics['classification_metrics']
            metrics_df = pd.DataFrame({
                'Precision': [class_metrics['0']['precision'], class_metrics['1']['precision']],
                'Recall': [class_metrics['0']['recall'], class_metrics['1']['recall']],
                'F1-Score': [class_metrics['0']['f1-score'], class_metrics['1']['f1-score']]
            }, index=['Away Win', 'Home Win'])
            
            sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax2)
            ax2.set_title('Classification Metrics by Class')
        
        # Home field advantage analysis
        if 'home_field_advantage' in performance_metrics:
            hfa_data = performance_metrics['home_field_advantage']
            hfa_values = [hfa_data['actual_home_win_rate'], hfa_data['predicted_home_win_rate']]
            hfa_labels = ['Actual', 'Predicted']
            
            bars3 = ax3.bar(hfa_labels, hfa_values, color=['orange', 'purple'], alpha=0.7)
            ax3.set_ylabel('Home Win Rate')
            ax3.set_title('Home Field Advantage: Actual vs Predicted')
            ax3.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='No Advantage')
            ax3.legend()
            
            # Add value labels
            for bar, value in zip(bars3, hfa_values):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                        f'{value:.3f}', ha='center', va='bottom')
        
        # Improvement visualization
        improvement = accuracy_data['improvement_over_baseline']
        ax4.barh(['Model Improvement'], [improvement], 
                color='green' if improvement > 0 else 'red', alpha=0.7)
        ax4.set_xlabel('Accuracy Improvement')
        ax4.set_title('Improvement Over Baseline')
        ax4.axvline(x=0, color='black', linestyle='-', alpha=0.5)
        
        # Add value label
        ax4.text(improvement + (0.001 if improvement > 0 else -0.001), 0, 
                f'{improvement:.4f}', ha='left' if improvement > 0 else 'right', va='center')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def plot_confidence_analysis(self, confidence_metrics, title="Prediction Confidence Analysis"):
        """
        Plot confidence analysis results.
        
        Parameters:
            confidence_metrics: Dictionary with confidence analysis data
            title: Plot title
        """
        if 'confidence_bins' not in confidence_metrics:
            print("No confidence bin data available.")
            return
        
        confidence_bins = confidence_metrics['confidence_bins']
        if not confidence_bins:
            print("No confidence bins to plot.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy by confidence range
        ranges = [bin_data['confidence_range'] for bin_data in confidence_bins]
        accuracies = [bin_data['accuracy'] for bin_data in confidence_bins]
        game_counts = [bin_data['game_count'] for bin_data in confidence_bins]
        
        bars1 = ax1.bar(ranges, accuracies, alpha=0.7, color='skyblue')
        ax1.set_xlabel('Confidence Range')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy by Confidence Level')
        ax1.tick_params(axis='x', rotation=45)
        ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Random Guess')
        ax1.legend()
        
        # Add value labels
        for bar, value in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Game count by confidence range
        bars2 = ax2.bar(ranges, game_counts, alpha=0.7, color='lightcoral')
        ax2.set_xlabel('Confidence Range')
        ax2.set_ylabel('Number of Games')
        ax2.set_title('Game Distribution by Confidence Level')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars2, game_counts):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    str(value), ha='center', va='bottom')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def create_dashboard(self, model_metrics, betting_metrics, feature_metrics, 
                        confidence_metrics=None):
        """
        Create a comprehensive analysis dashboard.
        
        Parameters:
            model_metrics: Model performance metrics
            betting_metrics: Betting simulation results
            feature_metrics: Feature importance data
            confidence_metrics: Optional confidence analysis data
        """
        print("=" * 80)
        print("MLB BETTING ANALYSIS DASHBOARD")
        print("=" * 80)
        
        # Plot model performance
        self.plot_model_performance_comparison(model_metrics, "Model Performance Analysis")
        
        # Plot feature importance
        if 'feature_importance_df' in feature_metrics:
            self.plot_feature_importance(feature_metrics['feature_importance_df'], 
                                        title="Top Feature Importance")
        
        # Plot feature categories
        if 'category_analysis' in feature_metrics:
            self.plot_feature_category_analysis(feature_metrics['category_analysis'],
                                               "Feature Category Analysis")
        
        # Plot betting results
        if 'all_results' in betting_metrics or betting_metrics:
            simulation_data = betting_metrics.get('all_results', betting_metrics)
            self.plot_betting_simulation_results(simulation_data, 
                                                title="Betting Strategy Analysis")
        
        # Plot confidence analysis if available
        if confidence_metrics:
            self.plot_confidence_analysis(confidence_metrics, 
                                        "Model Confidence Analysis")
        
        print("Dashboard generation complete!")


# Convenience functions for quick plotting
def quick_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """Quick confusion matrix plot."""
    viz = MLBVisualizationSuite()
    viz.plot_confusion_matrix(y_true, y_pred, title)


def quick_feature_importance(feature_importance_df, top_n=20):
    """Quick feature importance plot."""
    viz = MLBVisualizationSuite()
    viz.plot_feature_importance(feature_importance_df, top_n)


def quick_betting_results(simulation_results):
    """Quick betting simulation results plot."""
    viz = MLBVisualizationSuite()
    viz.plot_betting_simulation_results(simulation_results)


def quick_model_performance(performance_metrics):
    """Quick model performance overview."""
    viz = MLBVisualizationSuite()
    viz.plot_model_performance_comparison(performance_metrics)
