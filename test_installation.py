#!/usr/bin/env python3
"""
Installation Test Script for MLB Betting Analyzer

This script tests that all required dependencies are properly installed
and can be imported successfully.
"""

def test_imports():
    """Test all required package imports."""
    print("🔍 Testing package imports...")
    
    try:
        # Core data science libraries
        import numpy as np
        print("✅ numpy imported successfully")
        
        import pandas as pd
        print("✅ pandas imported successfully")
        
        # Machine learning
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        print("✅ scikit-learn imported successfully")
        
        # Excel reading
        import openpyxl
        print("✅ openpyxl imported successfully")
        
        # Visualization
        import matplotlib.pyplot as plt
        import seaborn as sns
        print("✅ matplotlib and seaborn imported successfully")
        
        # Jupyter (if available)
        try:
            import jupyter
            print("✅ jupyter imported successfully")
        except ImportError:
            print("⚠️ jupyter not found (optional)")
        
        # Additional libraries
        try:
            import scipy
            print("✅ scipy imported successfully")
        except ImportError:
            print("⚠️ scipy not found (optional)")
            
        try:
            import statsmodels
            print("✅ statsmodels imported successfully")
        except ImportError:
            print("⚠️ statsmodels not found (optional)")
            
        print("\n🎉 All core dependencies imported successfully!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("\n💡 Try running: pip install -r requirements.txt")
        return False


def test_versions():
    """Test package versions."""
    print("\n📦 Checking package versions...")
    
    try:
        import numpy
        print(f"   numpy: {numpy.__version__}")
    except:
        print("   numpy: not available")
    
    try:
        import pandas
        print(f"   pandas: {pandas.__version__}")
    except:
        print("   pandas: not available")
    
    try:
        import sklearn
        print(f"   scikit-learn: {sklearn.__version__}")
    except:
        print("   scikit-learn: not available")
    
    try:
        import matplotlib
        print(f"   matplotlib: {matplotlib.__version__}")
    except:
        print("   matplotlib: not available")


def test_basic_functionality():
    """Test basic functionality."""
    print("\n🧪 Testing basic functionality...")
    
    try:
        import numpy as np
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        
        # Create test data
        X = np.random.rand(100, 3)
        y = np.random.randint(0, 2, 100)
        df = pd.DataFrame(X, columns=['A', 'B', 'C'])
        
        # Test model
        model = LogisticRegression()
        model.fit(X, y)
        predictions = model.predict(X)
        
        print("✅ Basic ML pipeline works")
        print(f"   Test data shape: {X.shape}")
        print(f"   Predictions shape: {predictions.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False


if __name__ == "__main__":
    print("🚀 MLB Betting Analyzer - Installation Test")
    print("=" * 50)
    
    # Run tests
    imports_ok = test_imports()
    test_versions()
    functionality_ok = test_basic_functionality()
    
    print("\n" + "=" * 50)
    if imports_ok and functionality_ok:
        print("🎉 SUCCESS: All tests passed! Ready to run MLB analysis.")
        print("\n📋 Next steps:")
        print("   1. Place your data files in data/raw/")
        print("   2. Open notebooks/analysis.ipynb")
        print("   3. Run the analysis cells")
    else:
        print("❌ FAILURE: Some tests failed.")
        print("\n🔧 Troubleshooting:")
        print("   1. Run: pip install -r requirements.txt")
        print("   2. Check Python version (requires Python 3.6+)")
        print("   3. Consider using a virtual environment")
