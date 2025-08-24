

from setuptools import setup, find_packages

setup(
    name='mlb-betting-analyzer',
    version='0.1.0',
    author='Gentian',
    author_email='gmuhaxheri1@gmail.com',
    description='A modular Python script for automated analysis of MLB betting data.',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'pandas',
        'numpy',
        'scikit-learn',
        'matplotlib',
        'seaborn',
        'openpyxl',
        'jupyter'
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)