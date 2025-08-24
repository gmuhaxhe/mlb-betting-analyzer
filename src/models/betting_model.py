"""
MLB Betting Model

This module contains the MLBBettingModel class for training and evaluating 
machine learning models to predict MLB game outcomes for betting purposes.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class MLBBettingModel:
    """
    A machine learning model for predicting MLB game outcomes.
    
    This class handles feature preparation, model training, evaluation,
    and prediction for MLB betting analysis.
    """
    
    def __init__(self, random_state=42, max_iter=1000):
        """
        Initialize the MLB Betting Model.
        
        Parameters:
            random_state (int): Random state for reproducibility
            max_iter (int): Maximum iterations for logistic regression
        """
        self.model = LogisticRegression(random_state=random_state, max_iter=max_iter)
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.exclude_cols = None
        self.is_trained = False
        self.feature_importance = None
        self.performance_metrics = {}
        
    def prepare_features(self, df, exclude_cols=None):
        """
        Prepare features for training by excluding non-feature columns.
        
        Parameters:
            df (pd.DataFrame): The complete dataset
            exclude_cols (list): List of columns to exclude from features
            
        Returns:
            tuple: (X, y) feature matrix and target vector
        """
        if exclude_cols is None:
            exclude_cols = [
                'Date', 'HomeTeam', 'VisitingTeam', 'HomeStartingPitcherID', 
                'VisitorStartingPitcherID', 'HomeWin', 'HomeOdds', 'VisitorOdds'
            ]
        
        self.exclude_cols = exclude_cols
        self.feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Create feature matrix and target vector
        X = df[self.feature_cols].copy()
        y = df['HomeWin'].copy()
        
        return X, y
    
    def preprocess_data(self, X, y, test_size=0.2, random_state=42):
        """
        Preprocess data by handling missing values, splitting, and scaling.
        
        Parameters:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target vector
            test_size (float): Proportion of test set
            random_state (int): Random state for splitting
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled, y_train, y_test)
        """
        # Handle missing values
        X_clean = X.fillna(X.mean())
        
        # Handle infinite values
        inf_mask = np.isinf(X_clean)
        if inf_mask.any().any():
            X_clean = X_clean.replace([np.inf, -np.inf], np.nan).fillna(X_clean.mean())
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train(self, df, exclude_cols=None, test_size=0.2, random_state=42):
        """
        Complete training pipeline from raw data to trained model.
        
        Parameters:
            df (pd.DataFrame): Complete dataset with features and target
            exclude_cols (list): Columns to exclude from features
            test_size (float): Proportion of test set
            random_state (int): Random state for reproducibility
            
        Returns:
            dict: Training results including train/test split and metrics
        """
        # Prepare features
        X, y = self.prepare_features(df, exclude_cols)
        
        # Preprocess data
        X_train_scaled, X_test_scaled, y_train, y_test = self.preprocess_data(
            X, y, test_size, random_state
        )
        
        # Train the model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Calculate feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_cols,
            'coefficient': self.model.coef_[0],
            'abs_coefficient': np.abs(self.model.coef_[0])
        }).sort_values('abs_coefficient', ascending=False)
        
        # Store training results
        training_results = {
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_cols': self.feature_cols,
            'n_features': len(self.feature_cols)
        }
        
        return training_results
    
    def evaluate(self, X_train_scaled, X_test_scaled, y_train, y_test, show_plots=True):
        """
        Evaluate the trained model and generate performance metrics.
        
        Parameters:
            X_train_scaled: Scaled training features
            X_test_scaled: Scaled test features
            y_train: Training targets
            y_test: Test targets
            show_plots (bool): Whether to display evaluation plots
            
        Returns:
            dict: Comprehensive evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        y_train_proba = self.model.predict_proba(X_train_scaled)[:, 1]
        y_test_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate accuracies
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        # Calculate baseline accuracy
        baseline_accuracy = max(y_train.mean(), 1 - y_train.mean())
        
        # Store performance metrics
        self.performance_metrics = {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'baseline_accuracy': baseline_accuracy,
            'improvement': test_accuracy - baseline_accuracy,
            'y_test_proba': y_test_proba,
            'y_test_pred': y_test_pred,
            'classification_report': classification_report(
                y_test, y_test_pred, target_names=['Away Win', 'Home Win'], output_dict=True
            )
        }
        
        if show_plots:
            self._plot_evaluation(y_test, y_test_pred)
            self._plot_feature_importance()
        
        return self.performance_metrics
    
    def _plot_evaluation(self, y_test, y_test_pred):
        """Plot confusion matrix for model evaluation."""
        cm = confusion_matrix(y_test, y_test_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Away Win', 'Home Win'],
                    yticklabels=['Away Win', 'Home Win'])
        plt.title('Confusion Matrix - Home Team Win Prediction')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    
    def _plot_feature_importance(self, top_n=20):
        """Plot top feature importance."""
        top_features = self.feature_importance.head(top_n)
        colors = ['red' if coef < 0 else 'blue' for coef in top_features['coefficient']]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['coefficient'], color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Coefficient Value')
        plt.title(f'Top {top_n} Feature Coefficients (Red=Negative, Blue=Positive)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
    
    def predict_proba(self, X):
        """
        Predict probabilities for new data.
        
        Parameters:
            X: Features to predict on
            
        Returns:
            np.array: Prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def predict(self, X):
        """
        Make binary predictions for new data.
        
        Parameters:
            X: Features to predict on
            
        Returns:
            np.array: Binary predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self, top_n=None):
        """
        Get feature importance rankings.
        
        Parameters:
            top_n (int): Number of top features to return
            
        Returns:
            pd.DataFrame: Feature importance rankings
        """
        if self.feature_importance is None:
            raise ValueError("Model must be trained to get feature importance")
        
        if top_n is None:
            return self.feature_importance
        else:
            return self.feature_importance.head(top_n)
    
    def analyze_feature_types(self):
        """
        Analyze importance by feature type (rolling, season, pitcher stats).
        
        Returns:
            dict: Average importance by feature type
        """
        if self.feature_importance is None:
            raise ValueError("Model must be trained to analyze feature types")
        
        rolling_importance = self.feature_importance[
            self.feature_importance['feature'].str.contains('Rolling')
        ]['abs_coefficient'].mean()
        
        season_importance = self.feature_importance[
            self.feature_importance['feature'].str.contains('Season')
        ]['abs_coefficient'].mean()
        
        pitcher_importance = self.feature_importance[
            self.feature_importance['feature'].str.contains('Pitcher')
        ]['abs_coefficient'].mean()
        
        return {
            'rolling_stats': rolling_importance,
            'season_stats': season_importance,
            'pitcher_stats': pitcher_importance
        }
    
    def get_model_summary(self):
        """
        Get a comprehensive summary of the model performance.
        
        Returns:
            dict: Model summary statistics
        """
        if not self.performance_metrics:
            raise ValueError("Model must be evaluated to get summary")
        
        feature_type_importance = self.analyze_feature_types()
        
        summary = {
            'model_type': 'Logistic Regression',
            'n_features': len(self.feature_cols),
            'train_accuracy': self.performance_metrics['train_accuracy'],
            'test_accuracy': self.performance_metrics['test_accuracy'],
            'baseline_accuracy': self.performance_metrics['baseline_accuracy'],
            'improvement_over_baseline': self.performance_metrics['improvement'],
            'feature_type_importance': feature_type_importance
        }
        
        return summary


def train_mlb_betting_model(df, **kwargs):
    """
    Convenience function to train an MLB betting model.
    
    Parameters:
        df (pd.DataFrame): Complete dataset
        **kwargs: Additional arguments for model training
        
    Returns:
        tuple: (model, training_results, evaluation_metrics)
    """
    model = MLBBettingModel()
    training_results = model.train(df, **kwargs)
    evaluation_metrics = model.evaluate(
        training_results['X_train_scaled'],
        training_results['X_test_scaled'],
        training_results['y_train'],
        training_results['y_test']
    )
    
    return model, training_results, evaluation_metrics