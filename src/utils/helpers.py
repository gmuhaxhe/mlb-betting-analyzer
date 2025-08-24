def plot_betting_trends(data):
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(12, 6))
    sns.lineplot(data=data, x='Date', y='Profit', hue='Strategy')
    plt.title('Betting Trends Over Time')
    plt.xlabel('Date')
    plt.ylabel('Profit')
    plt.legend(title='Betting Strategy')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def log_message(message, log_file='betting_analysis.log'):
    with open(log_file, 'a') as f:
        f.write(f"{message}\n")

def calculate_roi(total_profit, total_investment):
    if total_investment == 0:
        return 0
    return (total_profit / total_investment) * 100

def clean_data(data):
    return data.dropna().reset_index(drop=True)