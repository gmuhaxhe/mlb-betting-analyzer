# mlb-betting-analyzer

This project provides a modular Python script for automated analysis of MLB betting data for any specified year between 2010 and 2021. The project includes functionalities for loading, preprocessing, and analyzing betting data, as well as simulating betting strategies.

## Project Structure

```
mlb-betting-analyzer
├── src
│   ├── data
│   │   ├── data_loader.py      # Functions for loading raw MLB betting data
│   │   └── data_preprocessor.py # Functions for cleaning and preprocessing data
│   ├── models
│   │   └── betting_model.py     # Class for training a betting prediction model
│   ├── analysis
│   │   ├── betting_simulator.py  # Class for simulating betting strategies
│   │   └── performance_analyzer.py # Functions for analyzing betting performance
│   └── utils
│       ├── config.py            # Configuration settings for the project
│       └── helpers.py           # Utility functions for data visualization and logging
├── data
│   ├── raw                      # Directory for raw data files from Retrosheet
│   └── processed                # Directory for processed data files
├── notebooks
│   └── analysis.ipynb          # Jupyter notebook for exploratory data analysis
├── tests
│   ├── test_data_loader.py      # Unit tests for data loading functions
│   └── test_betting_model.py     # Unit tests for the BettingModel class
├── requirements.txt             # Python dependencies required for the project
├── setup.py                     # Setup script for the project
└── README.md                    # Documentation for the project
```

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/yourusername/mlb-betting-analyzer.git
   cd mlb-betting-analyzer
   ```

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Load the data using the `data_loader.py` module.
2. Preprocess the data with the `data_preprocessor.py` module.
3. Train a betting prediction model using the `betting_model.py` module.
4. Simulate betting strategies with the `betting_simulator.py` module.
5. Analyze performance metrics using the `performance_analyzer.py` module.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for details.