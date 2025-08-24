import pandas as pd
import os

def load_game_log_data(file_path):
    """Load game log data from text files (gl*.txt)"""
    return pd.read_csv(file_path, header=None)

def load_odds_data(file_path):
    """Load betting odds data from Excel files"""
    return pd.read_excel(file_path, engine='openpyxl')

def load_game_logs(year):
    """Load game log data for a specific year (2013-2021)"""
    if year < 2010 or year > 2021:
        raise ValueError("Game log data is only available for years 2010-2021.")
    
    file_path = os.path.join('data', 'raw', f'gl{year}.txt')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Game log file not found: {file_path}")
    
    return load_game_log_data(file_path)

def load_betting_odds(year):
    """Load betting odds data for a specific year (2010-2021)"""
    if year < 2010 or year > 2021:
        raise ValueError("Betting odds data is only available for years 2010-2021.")
    
    file_path = os.path.join('data', 'raw', f'mlb-odds-{year}.xlsx')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Betting odds file not found: {file_path}")
    
    return load_odds_data(file_path)

def load_data_for_year(year):
    """Load both game log and betting odds data for a specific year"""
    if year < 2010 or year > 2021:
        raise ValueError("Year must be between 2010 and 2021.")
    
    odds_data = load_betting_odds(year)
    
    # Game log data is only available from 2013 onwards
    game_log_data = None
    if year >= 2010:
        game_log_data = load_game_logs(year)
    
    return game_log_data, odds_data

def get_available_years():
    """Get list of available years for each data type"""
    return {
        'game_logs': list(range(2010, 2022)),  # 2013-2021
        'betting_odds': list(range(2010, 2022))  # 2010-2021
    }

def load_all_game_logs():
    """Load all available game log data (2013-2021)"""
    all_data = []
    for year in range(2010, 2022):
        try:
            data = load_game_logs(year)
            data['year'] = year
            all_data.append(data)
        except FileNotFoundError:
            print(f"Warning: Game log file for {year} not found, skipping.")
    
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    else:
        return pd.DataFrame()

def load_all_betting_odds():
    """Load all available betting odds data (2010-2021)"""
    all_data = []
    for year in range(2010, 2022):
        try:
            data = load_betting_odds(year)
            data['year'] = year
            all_data.append(data)
        except FileNotFoundError:
            print(f"Warning: Betting odds file for {year} not found, skipping.")
    
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    else:
        return pd.DataFrame()