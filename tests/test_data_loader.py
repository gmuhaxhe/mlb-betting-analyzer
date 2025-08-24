import unittest
from src.data.data_loader import load_csv_data, load_excel_data

class TestDataLoader(unittest.TestCase):

    def test_load_csv_data(self):
        # Test loading CSV data
        data = load_csv_data('data/raw/retrosheet/sample_data.csv')
        self.assertIsNotNone(data)
        self.assertGreater(len(data), 0)

    def test_load_excel_data(self):
        # Test loading Excel data
        data = load_excel_data('data/raw/retrosheet/sample_data.xlsx')
        self.assertIsNotNone(data)
        self.assertGreater(len(data), 0)

if __name__ == '__main__':
    unittest.main()