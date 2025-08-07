"""
Data Generation Module for Multiple Linear Regression Project

This module contains functions to generate synthetic datasets for 
demonstrating multiple linear regression concepts.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def generate_data(n_samples: int = 100, random_state: int = 42) -> pd.DataFrame:
    """
    Generate synthetic dataset with CGPA, IQ, and LPA columns.
    
    LPA (Lakhs Per Annum) is linearly dependent on CGPA and IQ with added Gaussian noise.
    The relationship is: LPA = 2 * CGPA + 0.05 * IQ + noise
    
    Args:
        n_samples (int): Number of samples to generate (default: 100)
        random_state (int): Random seed for reproducibility (default: 42)
    
    Returns:
        pd.DataFrame: DataFrame with columns ['CGPA', 'IQ', 'LPA']
    """
    np.random.seed(random_state)
    
    # Generate CGPA values between 5.0 and 10.0
    cgpa = np.random.uniform(5.0, 10.0, n_samples)
    
    # Generate IQ values between 80 and 160
    iq = np.random.uniform(80, 160, n_samples)
    
    # Generate LPA with linear dependency and Gaussian noise
    # Base relationship: LPA = 2 * CGPA + 0.05 * IQ + noise
    noise = np.random.normal(0, 1, n_samples)  # Gaussian noise with std=1
    lpa = 2 * cgpa + 0.05 * iq + noise
    
    # Create DataFrame
    data = pd.DataFrame({
        'CGPA': cgpa,
        'IQ': iq,
        'LPA': lpa
    })
    
    return data


def get_data_summary(data: pd.DataFrame) -> dict:
    """
    Get summary statistics for the dataset.
    
    Args:
        data (pd.DataFrame): Input dataset
    
    Returns:
        dict: Summary statistics
    """
    summary = {
        'shape': data.shape,
        'columns': list(data.columns),
        'statistics': data.describe(),
        'correlations': data.corr()
    }
    
    return summary


if __name__ == "__main__":
    # Generate sample data for testing
    df = generate_data()
    print("Generated Dataset:")
    print(df.head())
    print(f"\nDataset shape: {df.shape}")
    print(f"\nSummary statistics:")
    print(df.describe())
