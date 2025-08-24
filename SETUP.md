# MLB Betting Analyzer - Setup Guide

## Using requirements.txt

The `requirements.txt` file specifies all the Python dependencies needed to run this project. Here's how to use it:

### 1. Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv mlb_env

# Activate virtual environment
# On Windows:
mlb_env\Scripts\activate
# On macOS/Linux:
source mlb_env/bin/activate
```

### 2. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### 3. Verify Installation

```bash
# Check installed packages
pip list

# Test imports in Python
python -c "import pandas, numpy, sklearn, matplotlib, seaborn; print('All imports successful!')"
```

### 4. Run the Analysis

```bash
# Start Jupyter notebook
jupyter notebook

# Navigate to notebooks/analysis.ipynb and run the cells
```

## Dependencies Explained

### Core Libraries
- **numpy**: Numerical computing
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms
- **openpyxl**: Excel file reading

### Visualization
- **matplotlib**: Basic plotting
- **seaborn**: Statistical visualizations
- **plotly**: Interactive plots (future enhancement)

### Development
- **jupyter**: Notebook environment
- **pytest**: Testing framework
- **black**: Code formatting
- **flake8**: Code linting

## Alternative Installation Methods

### Using setup.py (for development)
```bash
pip install -e .
```

### Using conda (if you prefer conda)
```bash
conda install numpy pandas scikit-learn matplotlib seaborn openpyxl jupyter
```

## Updating Dependencies

To update to latest versions:
```bash
pip install -r requirements.txt --upgrade
```

To generate current environment requirements:
```bash
pip freeze > requirements_freeze.txt
```
