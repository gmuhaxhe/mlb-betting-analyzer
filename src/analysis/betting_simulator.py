import pandas as pd
import numpy as np

# Betting Simulation Function
def improved_betting_simulation(predictions, true_outcomes, home_odds, away_odds, bet_amount=100, threshold=0.7):
    """
    Run betting simulation that can bet on either home or away teams
    
    Parameters:
        predictions: Array of home team win probabilities
        true_outcomes: Array of actual home team wins (True/False)
        home_odds: Array of home team odds
        away_odds: Array of away team odds
        bet_amount: Amount to bet per game
        threshold: Minimum confidence threshold to place a bet
    
    Returns:
        Dictionary with betting simulation results
    """
    results = {
        'bets_placed': [],
        'bet_history': [],
        'total_bets': 0,
        'winning_bets': 0,
        'total_profit': 0,
        'home_bets': 0,
        'away_bets': 0
    }
    
    for pred, actual, home_odd, away_odd in zip(predictions, true_outcomes, home_odds, away_odds):
        # Skip games with missing odds
        if pd.isna(home_odd) or pd.isna(away_odd):
            continue
            
        # Convert home team probability to away team probability
        away_prob = 1 - pred
        
        # Bet on the team with highest confidence
        if max(pred, away_prob) > threshold:
            results['total_bets'] += 1
            
            # Betting on home team
            if pred > away_prob:
                results['home_bets'] += 1
                if actual:  # Home team won
                    if home_odd > 0:
                        profit = bet_amount * (home_odd/100)
                    else:
                        profit = bet_amount * (100/abs(home_odd))
                    results['winning_bets'] += 1
                else:
                    profit = -bet_amount
                    
            # Betting on away team
            else:
                results['away_bets'] += 1
                if not actual:  # Away team won
                    if away_odd > 0:
                        profit = bet_amount * (away_odd/100)
                    else:
                        profit = bet_amount * (100/abs(away_odd))
                    results['winning_bets'] += 1
                else:
                    profit = -bet_amount
            
            results['bet_history'].append(profit)
            results['total_profit'] += profit
    
    # Calculate ROI
    if results['total_bets'] > 0:
        results['roi'] = (results['total_profit'] / (results['total_bets'] * bet_amount)) * 100
        results['win_rate'] = (results['winning_bets'] / results['total_bets']) * 100
    else:
        results['roi'] = 0
        results['win_rate'] = 0
        
    return results

print("Betting simulation function defined successfully!")

def analyze_betting_performance(simulation_results):
    """
    Analyze betting simulation results and extract key performance metrics.
    
    Parameters:
        simulation_results: Dictionary of simulation results by threshold
        
    Returns:
        Dictionary with performance analysis
    """
    if not simulation_results:
        return {}
    
    # Find best performing threshold
    best_threshold = max(simulation_results.keys(), 
                        key=lambda x: simulation_results[x]['roi'])
    best_results = simulation_results[best_threshold]
    
    # Extract performance metrics
    performance_metrics = {
        'best_threshold': best_threshold,
        'best_roi': best_results['roi'],
        'best_win_rate': best_results['win_rate'],
        'best_total_profit': best_results['total_profit'],
        'best_total_bets': best_results['total_bets'],
        'best_home_bets': best_results['home_bets'],
        'best_away_bets': best_results['away_bets'],
    }
    
    # Risk assessment for best strategy
    if best_results['bet_history']:
        profits = np.array(best_results['bet_history'])
        performance_metrics.update({
            'avg_profit_per_bet': profits.mean(),
            'profit_std_dev': profits.std(),
            'best_single_bet': profits.max(),
            'worst_single_bet': profits.min(),
            'profitable_bet_percentage': (profits > 0).mean() * 100
        })
    
    # Threshold comparison data
    thresholds = list(simulation_results.keys())
    performance_metrics['threshold_comparison'] = {
        'thresholds': thresholds,
        'roi_values': [simulation_results[t]['roi'] for t in thresholds],
        'win_rates': [simulation_results[t]['win_rate'] for t in thresholds],
        'bet_counts': [simulation_results[t]['total_bets'] for t in thresholds]
    }
    
    return performance_metrics


def optimize_threshold(model, X_test, y_test, odds_data, 
                      thresholds=None, bet_amount=100):
    """
    Find optimal confidence threshold for betting strategy.
    
    Parameters:
        model: Trained ML model
        X_test: Test features
        y_test: Test targets
        odds_data: DataFrame with HomeOdds and VisitorOdds columns
        thresholds: List of thresholds to test (default: [0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
        bet_amount: Amount to bet per game
        
    Returns:
        Dictionary with optimization results
    """
    if thresholds is None:
        thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    
    # Get model predictions
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    simulation_results = {}
    
    for threshold in thresholds:
        results = improved_betting_simulation(
            predictions=y_test_proba,
            true_outcomes=y_test.values,
            home_odds=odds_data['HomeOdds'].values,
            away_odds=odds_data['VisitorOdds'].values,
            bet_amount=bet_amount,
            threshold=threshold
        )
        simulation_results[threshold] = results
    
    # Find optimal threshold (based on ROI)
    optimal_threshold = max(simulation_results.keys(), 
                           key=lambda x: simulation_results[x]['roi'])
    
    optimization_results = {
        'optimal_threshold': optimal_threshold,
        'optimal_results': simulation_results[optimal_threshold],
        'all_results': simulation_results,
        'performance_metrics': analyze_betting_performance(simulation_results)
    }
    
    return optimization_results