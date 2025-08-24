"""
MLB Performance Analyzer

This module provides comprehensive performance analysis tools for MLB betting models,
including model evaluation, confidence analysis, and betting strategy assessment.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class MLBPerformanceAnalyzer:
    """
    A comprehensive performance analyzer for MLB betting models.
    
    This class provides methods for analyzing model performance, prediction confidence,
    feature importance, and betting strategy effectiveness.
    """
    
    def __init__(self):
        """Initialize the performance analyzer."""
        self.analysis_cache = {}
        
    def analyze_model_performance(self, model, X_train, X_test, y_train, y_test, y_test_proba):
        """
        Comprehensive model performance analysis.
        
        Parameters:
            model: Trained ML model
            X_train, X_test: Training and test features
            y_train, y_test: Training and test targets
            y_test_proba: Test set prediction probabilities
            
        Returns:
            dict: Comprehensive performance metrics
        """
        # Basic accuracy metrics
        train_accuracy = model.score(X_train, y_train)
        test_accuracy = accuracy_score(y_test, model.predict(X_test))
        baseline_accuracy = max(y_train.mean(), 1 - y_train.mean())
        
        # Prediction analysis
        y_test_pred = model.predict(X_test)
        classification_rep = classification_report(
            y_test, y_test_pred, 
            target_names=['Away Win', 'Home Win'], 
            output_dict=True
        )
        
        # Home field advantage analysis
        actual_home_win_rate = y_train.mean()
        predicted_home_win_rate = y_test_proba.mean()
        
        performance_metrics = {
            'model_accuracy': {
                'train_accuracy': train_accuracy,
                'test_accuracy': test_accuracy,
                'baseline_accuracy': baseline_accuracy,
                'improvement_over_baseline': test_accuracy - baseline_accuracy
            },
            'classification_metrics': classification_rep,
            'home_field_advantage': {
                'actual_home_win_rate': actual_home_win_rate,
                'predicted_home_win_rate': predicted_home_win_rate,
                'home_advantage_detected': predicted_home_win_rate > 0.5
            },
            'confusion_matrix': confusion_matrix(y_test, y_test_pred).tolist()
        }
        
        return performance_metrics
    
    def analyze_prediction_confidence(self, y_test, y_test_pred, y_test_proba, 
                                    confidence_bins=None):
        """
        Analyze model performance across different confidence levels.
        
        Parameters:
            y_test: True test labels
            y_test_pred: Predicted test labels
            y_test_proba: Prediction probabilities
            confidence_bins: List of confidence thresholds
            
        Returns:
            dict: Confidence analysis results
        """
        if confidence_bins is None:
            confidence_bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        
        confidence_analysis = []
        
        for i in range(len(confidence_bins) - 1):
            low, high = confidence_bins[i], confidence_bins[i + 1]
            mask = (y_test_proba >= low) & (y_test_proba < high)
            
            if mask.sum() > 0:
                conf_accuracy = accuracy_score(y_test[mask], y_test_pred[mask])
                confidence_analysis.append({
                    'confidence_range': f"{low:.1f}-{high:.1f}",
                    'game_count': mask.sum(),
                    'accuracy': conf_accuracy,
                    'percentage_of_games': (mask.sum() / len(y_test)) * 100
                })
        
        return {
            'confidence_bins': confidence_analysis,
            'high_confidence_games': sum(1 for p in y_test_proba if p > 0.7 or p < 0.3),
            'medium_confidence_games': sum(1 for p in y_test_proba if 0.3 <= p <= 0.7),
            'avg_confidence': y_test_proba.mean(),
            'confidence_spread': y_test_proba.std()
        }
    
    def analyze_feature_importance(self, model, feature_names):
        """
        Analyze feature importance and categorize by feature type.
        
        Parameters:
            model: Trained model with feature coefficients
            feature_names: List of feature names
            
        Returns:
            dict: Feature importance analysis
        """
        if not hasattr(model, 'coef_'):
            return {'error': 'Model does not have feature coefficients'}
        
        # Create feature importance dataframe
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'coefficient': model.coef_[0],
            'abs_coefficient': np.abs(model.coef_[0])
        }).sort_values('abs_coefficient', ascending=False)
        
        # Categorize features
        rolling_features = feature_importance[
            feature_importance['feature'].str.contains('Rolling', case=False)
        ]
        season_features = feature_importance[
            feature_importance['feature'].str.contains('Season', case=False)
        ]
        pitcher_features = feature_importance[
            feature_importance['feature'].str.contains('Pitcher', case=False)
        ]
        
        # Calculate category importance
        category_importance = {
            'rolling_stats': {
                'avg_importance': rolling_features['abs_coefficient'].mean(),
                'top_features': rolling_features.head(5)['feature'].tolist(),
                'count': len(rolling_features)
            },
            'season_stats': {
                'avg_importance': season_features['abs_coefficient'].mean(),
                'top_features': season_features.head(5)['feature'].tolist(),
                'count': len(season_features)
            },
            'pitcher_stats': {
                'avg_importance': pitcher_features['abs_coefficient'].mean(),
                'top_features': pitcher_features.head(5)['feature'].tolist(),
                'count': len(pitcher_features)
            }
        }
        
        return {
            'feature_importance_df': feature_importance,
            'top_features': feature_importance.head(20),
            'category_analysis': category_importance,
            'most_positive_features': feature_importance.nlargest(10, 'coefficient'),
            'most_negative_features': feature_importance.nsmallest(10, 'coefficient')
        }
    
    def analyze_betting_performance(self, simulation_results, bet_amount=100):
        """
        Comprehensive analysis of betting simulation results.
        
        Parameters:
            simulation_results: Dictionary of simulation results by threshold
            bet_amount: Betting amount per game
            
        Returns:
            dict: Betting performance analysis
        """
        if not simulation_results:
            return {'error': 'No simulation results provided'}
        
        # Find best performing threshold
        best_threshold = max(simulation_results.keys(), 
                           key=lambda x: simulation_results[x]['roi'])
        best_results = simulation_results[best_threshold]
        
        # Calculate summary statistics
        all_rois = [results['roi'] for results in simulation_results.values()]
        all_win_rates = [results['win_rate'] for results in simulation_results.values()]
        
        # Risk assessment for best strategy
        risk_metrics = {}
        if best_results['bet_history']:
            profits = np.array(best_results['bet_history'])
            risk_metrics = {
                'avg_profit_per_bet': profits.mean(),
                'profit_std_dev': profits.std(),
                'best_single_bet': profits.max(),
                'worst_single_bet': profits.min(),
                'profitable_bet_percentage': (profits > 0).mean() * 100,
                'max_consecutive_losses': self._calculate_max_consecutive_losses(profits),
                'sharpe_ratio': profits.mean() / profits.std() if profits.std() > 0 else 0
            }
        
        # Performance comparison
        performance_analysis = {
            'best_strategy': {
                'threshold': best_threshold,
                'roi': best_results['roi'],
                'win_rate': best_results['win_rate'],
                'total_profit': best_results['total_profit'],
                'total_bets': best_results['total_bets'],
                'home_bets': best_results['home_bets'],
                'away_bets': best_results['away_bets']
            },
            'threshold_summary': {
                'best_roi': max(all_rois),
                'worst_roi': min(all_rois),
                'avg_roi': np.mean(all_rois),
                'roi_std': np.std(all_rois),
                'best_win_rate': max(all_win_rates),
                'avg_win_rate': np.mean(all_win_rates)
            },
            'risk_assessment': risk_metrics,
            'strategy_comparison': self._compare_strategies(simulation_results),
            'threshold_analysis': self._analyze_threshold_trends(simulation_results)
        }
        
        return performance_analysis
    
    def _calculate_max_consecutive_losses(self, profits):
        """Calculate maximum consecutive losses."""
        if len(profits) == 0:
            return 0
        
        max_consecutive = 0
        current_consecutive = 0
        
        for profit in profits:
            if profit < 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def _compare_strategies(self, simulation_results):
        """Compare different threshold strategies."""
        strategies = []
        
        for threshold, results in simulation_results.items():
            strategy = {
                'threshold': threshold,
                'roi': results['roi'],
                'win_rate': results['win_rate'],
                'total_bets': results['total_bets'],
                'risk_adjusted_return': results['roi'] / max(1, results['total_bets']) * 100
            }
            strategies.append(strategy)
        
        # Sort by ROI
        strategies.sort(key=lambda x: x['roi'], reverse=True)
        
        return {
            'ranked_strategies': strategies,
            'roi_leader': strategies[0] if strategies else None,
            'most_active': max(strategies, key=lambda x: x['total_bets']) if strategies else None,
            'best_win_rate': max(strategies, key=lambda x: x['win_rate']) if strategies else None
        }
    
    def _analyze_threshold_trends(self, simulation_results):
        """Analyze trends across different thresholds."""
        thresholds = sorted(simulation_results.keys())
        
        roi_trend = [simulation_results[t]['roi'] for t in thresholds]
        bet_count_trend = [simulation_results[t]['total_bets'] for t in thresholds]
        win_rate_trend = [simulation_results[t]['win_rate'] for t in thresholds]
        
        return {
            'roi_trend': roi_trend,
            'bet_count_trend': bet_count_trend,
            'win_rate_trend': win_rate_trend,
            'optimal_threshold_range': self._find_optimal_range(thresholds, roi_trend),
            'trade_off_analysis': {
                'volume_vs_selectivity': list(zip(thresholds, bet_count_trend)),
                'accuracy_vs_volume': list(zip(bet_count_trend, win_rate_trend))
            }
        }
    
    def _find_optimal_range(self, thresholds, roi_values):
        """Find the range of thresholds with consistently good ROI."""
        positive_roi_thresholds = [t for t, roi in zip(thresholds, roi_values) if roi > 0]
        
        if not positive_roi_thresholds:
            return None
        
        return {
            'min_threshold': min(positive_roi_thresholds),
            'max_threshold': max(positive_roi_thresholds),
            'recommended_range': f"{min(positive_roi_thresholds):.2f} - {max(positive_roi_thresholds):.2f}"
        }
    
    def generate_performance_report(self, model_metrics, confidence_metrics, 
                                  betting_metrics, feature_metrics):
        """
        Generate a comprehensive performance report.
        
        Parameters:
            model_metrics: Model performance metrics
            confidence_metrics: Confidence analysis metrics
            betting_metrics: Betting performance metrics
            feature_metrics: Feature importance metrics
            
        Returns:
            dict: Comprehensive performance report
        """
        report = {
            'executive_summary': {
                'model_accuracy': model_metrics['model_accuracy']['test_accuracy'],
                'improvement_over_baseline': model_metrics['model_accuracy']['improvement_over_baseline'],
                'best_betting_roi': betting_metrics['best_strategy']['roi'],
                'optimal_threshold': betting_metrics['best_strategy']['threshold'],
                'total_features': len(feature_metrics['feature_importance_df']),
                'home_field_advantage': model_metrics['home_field_advantage']['actual_home_win_rate']
            },
            'detailed_analysis': {
                'model_performance': model_metrics,
                'confidence_analysis': confidence_metrics,
                'betting_performance': betting_metrics,
                'feature_importance': feature_metrics
            },
            'recommendations': self._generate_recommendations(
                model_metrics, betting_metrics, feature_metrics
            )
        }
        
        return report
    
    def _generate_recommendations(self, model_metrics, betting_metrics, feature_metrics):
        """Generate actionable recommendations based on analysis."""
        recommendations = []
        
        # Model performance recommendations
        improvement = model_metrics['model_accuracy']['improvement_over_baseline']
        if improvement < 0.02:
            recommendations.append({
                'category': 'model_improvement',
                'priority': 'high',
                'message': 'Model shows minimal improvement over baseline. Consider feature engineering or different algorithms.'
            })
        
        # Betting strategy recommendations
        best_roi = betting_metrics['best_strategy']['roi']
        if best_roi > 5:
            recommendations.append({
                'category': 'betting_strategy',
                'priority': 'medium',
                'message': f'Strong ROI of {best_roi:.1f}% detected. Consider increasing bet size gradually.'
            })
        elif best_roi < 0:
            recommendations.append({
                'category': 'betting_strategy',
                'priority': 'high',
                'message': 'Negative ROI detected. Avoid betting or improve model before implementation.'
            })
        
        # Feature importance recommendations
        top_category = max(
            feature_metrics['category_analysis'].items(),
            key=lambda x: x[1]['avg_importance']
        )[0]
        
        recommendations.append({
            'category': 'feature_engineering',
            'priority': 'low',
            'message': f'{top_category} features are most important. Consider expanding this category.'
        })
        
        return recommendations
    
    def print_performance_summary(self, performance_report):
        """Print a formatted performance summary."""
        print("=" * 60)
        print("MLB BETTING MODEL PERFORMANCE REPORT")
        print("=" * 60)
        
        summary = performance_report['executive_summary']
        
        print(f"Model Accuracy: {summary['model_accuracy']:.4f}")
        print(f"Improvement over Baseline: {summary['improvement_over_baseline']:.4f}")
        print(f"Best Betting ROI: {summary['best_betting_roi']:.2f}%")
        print(f"Optimal Threshold: {summary['optimal_threshold']:.2f}")
        print(f"Total Features: {summary['total_features']}")
        print(f"Home Field Advantage: {summary['home_field_advantage']:.3f}")
        
        print("\nKEY RECOMMENDATIONS:")
        for rec in performance_report['recommendations']:
            priority_symbol = "🔴" if rec['priority'] == 'high' else "🟡" if rec['priority'] == 'medium' else "🟢"
            print(f"{priority_symbol} {rec['message']}")


# Legacy function for backward compatibility
def calculate_roi(total_profit, total_bets):
    """Calculate ROI for betting results."""
    if total_bets == 0:
        return 0
    return (total_profit / total_bets) * 100


def analyze_performance(betting_results):
    """Legacy function for basic performance analysis."""
    total_bets = betting_results['total_bets']
    winning_bets = betting_results['winning_bets']
    total_profit = betting_results['total_profit']
    
    roi = calculate_roi(total_profit, total_bets)
    win_rate = (winning_bets / total_bets) * 100 if total_bets > 0 else 0
    
    performance_metrics = {
        'Total Bets': total_bets,
        'Winning Bets': winning_bets,
        'Total Profit': total_profit,
        'ROI (%)': roi,
        'Win Rate (%)': win_rate
    }
    
    return performance_metrics


def print_performance_metrics(metrics):
    """Legacy function for printing performance metrics."""
    for key, value in metrics.items():
        print(f"{key}: {value}")