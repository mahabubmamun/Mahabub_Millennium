"""
Data loading module for automobile dataset.
Handles fetching data from UCI repository or backup URL.
"""

import pandas as pd
from typing import Optional


def load_automobile_data() -> pd.DataFrame:
    """
    Load automobile dataset from UCI repository or backup URL.
    
    Returns:
        pd.DataFrame: Combined features and targets dataframe
        
    Raises:
        Exception: If both UCI repository and URL loading fail
    """
    try:
        data = _load_from_uci()
        print("✓ Dataset loaded from UCI repository")
        return data
    except Exception as e:
        print(f"UCI repository failed: {e}")
        print("Loading from URL...")
        data = _load_from_url()
        print("✓ Dataset loaded from URL")
        return data


def _load_from_uci() -> pd.DataFrame:
    """
    Load data from UCI ML repository.
    
    Returns:
        pd.DataFrame: Combined features and targets
    """
    from ucimlrepo import fetch_ucirepo
    
    automobile = fetch_ucirepo(id=10)
    features = automobile.data.features
    targets = automobile.data.targets
    data = pd.concat([features, targets], axis=1)
    
    return data


def _load_from_url() -> pd.DataFrame:
    """
    Load data from backup URL source.
    
    Returns:
        pd.DataFrame: Automobile dataset with proper column names
    """
    column_names = [
        'symboling', 'normalized-losses', 'make', 'fuel-type', 'aspiration',
        'num-of-doors', 'body-style', 'drive-wheels', 'engine-location',
        'wheel-base', 'length', 'width', 'height', 'curb-weight',
        'engine-type', 'num-of-cylinders', 'engine-size', 'fuel-system',
        'bore', 'stroke', 'compression-ratio', 'horsepower', 'peak-rpm',
        'city-mpg', 'highway-mpg', 'price'
    ]
    
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data'
    data = pd.read_csv(url, names=column_names, na_values='?')
    
    return data