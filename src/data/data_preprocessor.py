import pandas as pd
import numpy as np

def get_retrosheet_columns():
    """
    Defines the column names for Retrosheet game log data.
    
    Returns:
        list: List of column names for Retrosheet game log files.
    """
    # Define the base column names for Retrosheet game log data
    columns = [
        'Date', 'GameNumber', 'DayOfWeek', 'VisitingTeam', 'VisitingLeague', 'VisitingGameNumber',
        'HomeTeam', 'HomeLeague', 'HomeGameNumber', 'VisitorScore', 'HomeScore', 'GameLength',
        'DayNight', 'Completion', 'Forfeit', 'Protest', 'ParkID', 'Attendance', 'GameTime',
        'VisitorLineScore', 'HomeLineScore', 'VisitorAB', 'VisitorH', 'VisitorDoubles', 'VisitorTriples',
        'VisitorHR', 'VisitorRBI', 'VisitorSH', 'VisitorSF', 'VisitorHBP', 'VisitorBB', 'VisitorIBB',
        'VisitorK', 'VisitorSB', 'VisitorCS', 'VisitorGIDP', 'VisitorCI', 'VisitorLOB', 'VisitorPitchers',
        'VisitorER', 'VisitorTeamER', 'VisitorWP', 'VisitorBalks','VisitorPO','VisitorAss','VisitorErr','VisitorPB',
        'VisitorDP','VisitorTP', 'HomeAB', 'HomeH', 'HomeDoubles',
        'HomeTriples', 'HomeHR', 'HomeRBI', 'HomeSH', 'HomeSF', 'HomeHBP', 'HomeBB', 'HomeIBB',
        'HomeK', 'HomeSB', 'HomeCS', 'HomeGIDP', 'HomeCI', 'HomeLOB', 'HomePitchers', 'HomeER',
        'HomeTeamER', 'HomeWP', 'HomeBalks','HomePO','HomeAss','HomeErr','HomePB',
        'HomeDP','HomeTP', 'HPUmpireID', 'HPUmpireName', '1BUmpireID', '1BUmpireName',
        '2BUmpireID', '2BUmpireName', '3BUmpireID', '3BUmpireName', 'LFUmpireID', 'LFUmpireName',
        'RFUmpireID', 'RFUmpireName', 'VisitorManagerID', 'VisitorManagerName', 'HomeManagerID',
        'HomeManagerName', 'WinningPitcherID', 'WinningPitcherName', 'LosingPitcherID', 'LosingPitcherName',
        'SavePitcherID', 'SavePitcherName', 'GameWinningRBIID', 'GameWinningRBIName', 'VisitorStartingPitcherID',
        'VisitorStartingPitcherName', 'HomeStartingPitcherID', 'HomeStartingPitcherName'
    ]

    # Add player information (correct format)
    for team in ['Visitor', 'Home']:
        # Add starting players (9 players per team)
        for pos in range(1, 10):
            columns.extend([
                f'{team}Starting{pos}ID',     # Player ID
                f'{team}Starting{pos}Name'    # Player Name
            ])

    # Add batting position for starting players (one column per player)
    for team in ['Visitor', 'Home']:
        for pos in range(1, 10):
            columns.append(f'{team}Batter{pos}Position')

    # Add additional info columns
    columns.append('AdditionalInfo')
    columns.append('AcquisitionInfo')
    
    return columns

def load_and_structure_game_log(file_path):
    """
    Loads a Retrosheet game log file and applies proper column names.
    
    Parameters:
        file_path (str): Path to the game log file.
        
    Returns:
        pd.DataFrame: DataFrame with properly named columns.
    """
    columns = get_retrosheet_columns()
    df = pd.read_csv(file_path, header=None, names=columns)
    return df

def create_enhanced_dataframe(df):
    """
    Creates an enhanced dataframe with team and pitcher rolling statistics.
    
    Parameters:
        df (pd.DataFrame): The game log DataFrame with proper column names.
        
    Returns:
        pd.DataFrame: Enhanced DataFrame with rolling statistics.
    """
    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'], format='%Y%m%d')
    
    # Create base dataframe with core columns
    enhanced_df = pd.DataFrame({
        'Date': df['Date'],
        'HomeTeam': df['HomeTeam'],
        'VisitingTeam': df['VisitingTeam'],
        'HomeStartingPitcherID': df['HomeStartingPitcherID'],
        'VisitorStartingPitcherID': df['VisitorStartingPitcherID'],
        'HomeWin': df['HomeScore'] > df['VisitorScore']
    })
    
    # Calculate team statistics (10-game rolling window)
    team_stats = {
        'AB': ['HomeAB', 'VisitorAB'],
        'H': ['HomeH', 'VisitorH'],
        'HR': ['HomeHR', 'VisitorHR'],
        'BB': ['HomeBB', 'VisitorBB'],
        'K': ['HomeK', 'VisitorK'],
        'LOB': ['HomeLOB', 'VisitorLOB'],
        'RBI': ['HomeRBI', 'VisitorRBI'],
        'Doubles': ['HomeDoubles', 'VisitorDoubles'],
        'Triples': ['HomeTriples', 'VisitorTriples'],
        'SB': ['HomeSB', 'VisitorSB'],
        'CS': ['HomeCS', 'VisitorCS'],
        'HBP': ['HomeHBP', 'VisitorHBP'],
        'SF': ['HomeSF', 'VisitorSF'],
        'SH': ['HomeSH', 'VisitorSH']
    }
    
    # Calculate rolling stats using correct column names
    for stat, cols in team_stats.items():
        home_col, visitor_col = cols
        # Home team rolling stats
        enhanced_df[f'Home_Rolling_{stat}'] = df.groupby('HomeTeam')[home_col].transform(
            lambda x: x.rolling(window=10, min_periods=1).mean())
        
        # Visiting team rolling stats
        enhanced_df[f'Visitor_Rolling_{stat}'] = df.groupby('VisitingTeam')[visitor_col].transform(
            lambda x: x.rolling(window=10, min_periods=1).mean())
    
    # Add rolling runs (using Score columns)
    enhanced_df['Home_Rolling_R'] = df.groupby('HomeTeam')['HomeScore'].transform(
        lambda x: x.rolling(window=10, min_periods=1).mean())
    enhanced_df['Visitor_Rolling_R'] = df.groupby('VisitingTeam')['VisitorScore'].transform(
        lambda x: x.rolling(window=10, min_periods=1).mean())

    # Add pitcher rolling statistics
    for team in ['Home', 'Visitor']:
        pitcher_stats = ['ER', 'K', 'BB', 'HR']
        for stat in pitcher_stats:
            enhanced_df[f'{team}_Pitcher_Rolling_{stat}'] = df.groupby(f'{team}StartingPitcherID')[f'{team}{stat}'].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean())

    # Add season statistics (cumulative averages up to each game)
    # Team season stats for runs
    enhanced_df['Home_Season_R'] = df.groupby('HomeTeam')['HomeScore'].transform(
        lambda x: x.expanding().mean())
    enhanced_df['Visitor_Season_R'] = df.groupby('VisitingTeam')['VisitorScore'].transform(
        lambda x: x.expanding().mean())
    
    # Team season stats for other statistics
    for stat, cols in team_stats.items():
        home_col, visitor_col = cols
        # Home team season stats
        enhanced_df[f'Home_Season_{stat}'] = df.groupby('HomeTeam')[home_col].transform(
            lambda x: x.expanding().mean())
        
        # Visiting team season stats
        enhanced_df[f'Visitor_Season_{stat}'] = df.groupby('VisitingTeam')[visitor_col].transform(
            lambda x: x.expanding().mean())

    return enhanced_df

def clean_odds_data(odds_df, year):
    """
    Cleans and processes betting odds data.
    
    Parameters:
        odds_df (pd.DataFrame): Raw odds DataFrame from Excel file.
        year (int): The year of the data for proper date formatting.
        
    Returns:
        pd.DataFrame: Cleaned odds DataFrame with proper team names and dates.
    """
    # Make a copy to avoid modifying the original
    cleaned_odds = odds_df.copy()
    
    # Convert date format (assuming the date column contains MMDD format)
    cleaned_odds['Date'] = cleaned_odds['Date'].apply(
        lambda x: pd.to_datetime(f'{year}{x:04d}', format='%Y%m%d')
    )
    
    # Team name mapping to match Retrosheet format
    team_mapping = {
        'SDG': 'SDN', 'STL': 'SLN', 'SFO': 'SFN', 'LOS': 'LAN',
        'NYY': 'NYA', 'KAN': 'KCA', 'LAA': 'ANA', 'CUB': 'CHN',
        'NYM': 'NYN', 'MIA': 'FLO', 'CWS': 'CHA', 'TAM': 'TBA'
    }
    cleaned_odds['Team'] = cleaned_odds['Team'].replace(team_mapping)
    
    return cleaned_odds

def create_game_odds_dataframe(cleaned_odds_df):
    """
    Converts odds data from team-level rows to game-level rows.
    
    Parameters:
        cleaned_odds_df (pd.DataFrame): Cleaned odds DataFrame with team-level data.
        
    Returns:
        pd.DataFrame: Game-level odds DataFrame with home/visitor odds.
    """
    game_odds = pd.DataFrame()
    
    # Process pairs of rows (away team followed by home team)
    for i in range(0, len(cleaned_odds_df), 2):
        if i + 1 < len(cleaned_odds_df):  # Ensure we have a pair
            away_game = cleaned_odds_df.iloc[i]
            home_game = cleaned_odds_df.iloc[i+1]
            
            # Create game row
            game_row = pd.DataFrame({
                'Date': [away_game['Date']],
                'VisitingTeam': [away_game['Team']],
                'HomeTeam': [home_game['Team']],
                'VisitorOdds': [away_game['Close']],
                'HomeOdds': [home_game['Close']]
            })
            
            game_odds = pd.concat([game_odds, game_row], ignore_index=True)
    
    return game_odds

def merge_retrosheet_with_odds(retrosheet_df, odds_df, year):
    """
    Merges Retrosheet game data with betting odds data.
    
    Parameters:
        retrosheet_df (pd.DataFrame): Enhanced Retrosheet DataFrame.
        odds_df (pd.DataFrame): Raw odds DataFrame from Excel file.
        year (int): The year of the data.
        
    Returns:
        pd.DataFrame: Merged DataFrame with game data and betting odds.
    """
    # Clean the odds data
    cleaned_odds = clean_odds_data(odds_df, year)
    
    # Convert to game-level format
    game_odds = create_game_odds_dataframe(cleaned_odds)
    
    # Merge with retrosheet data
    merged_df = pd.merge(
        retrosheet_df,
        game_odds[['Date', 'HomeTeam', 'VisitingTeam', 'HomeOdds', 'VisitorOdds']],
        on=['Date', 'HomeTeam', 'VisitingTeam'],
        how='left'
    )
    
    return merged_df

def process_complete_dataset(game_log_path, odds_path, year):
    """
    Complete pipeline to process game log and odds data into a merged DataFrame.
    
    Parameters:
        game_log_path (str): Path to the game log file.
        odds_path (str): Path to the odds Excel file.
        year (int): The year of the data.
        
    Returns:
        pd.DataFrame: Complete DataFrame with game data, statistics, and odds.
    """
    # Load and structure game log data
    raw_df = load_and_structure_game_log(game_log_path)
    
    # Create enhanced dataframe with rolling and season stats
    enhanced_df = create_enhanced_dataframe(raw_df)
    
    # Load odds data
    odds_df = pd.read_excel(odds_path, engine='openpyxl')
    
    # Merge everything together
    final_df = merge_retrosheet_with_odds(enhanced_df, odds_df, year)
    
    return final_df
