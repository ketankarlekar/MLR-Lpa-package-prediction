"""
Model Training Module for Multiple Linear Regression Project

This module contains functions to train and evaluate multiple linear regression models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Tuple, Dict
import joblib


def split_data(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split the dataset into training and testing sets.
    
    Args:
        data (pd.DataFrame): Dataset with features and target
        test_size (float): Proportion of dataset for testing (default: 0.2)
        random_state (int): Random seed for reproducibility (default: 42)
    
    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    # Features (CGPA and IQ)
    X = data[['CGPA', 'IQ']].values
    # Target (LPA)
    y = data['LPA'].values
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """
    Train a Multiple Linear Regression model.
    
    Args:
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training target values
    
    Returns:
        LinearRegression: Trained model
    """
    # Initialize the model
    model = LinearRegression()
    
    # Train the model
    model.fit(X_train, y_train)
    
    return model


def evaluate_model(model: LinearRegression, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    Evaluate the trained model on test data.
    
    Args:
        model (LinearRegression): Trained model
        X_test (np.ndarray): Test features
        y_test (np.ndarray): Test target values
    
    Returns:
        Dict[str, float]: Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    metrics = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2_Score': r2
    }
    
    return metrics, y_pred


def get_model_coefficients(model: LinearRegression) -> Dict[str, float]:
    """
    Extract model coefficients and intercept.
    
    Args:
        model (LinearRegression): Trained model
    
    Returns:
        Dict[str, float]: Model coefficients and intercept
    """
    coefficients = {
        'CGPA_coefficient': model.coef_[0],
        'IQ_coefficient': model.coef_[1],
        'intercept': model.intercept_
    }
    
    return coefficients


def predict_lpa(model: LinearRegression, cgpa: float, iq: float) -> float:
    """
    Predict LPA for given CGPA and IQ values.
    
    Args:
        model (LinearRegression): Trained model
        cgpa (float): CGPA value
        iq (float): IQ value
    
    Returns:
        float: Predicted LPA value
    """
    # Prepare input data
    input_data = np.array([[cgpa, iq]])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    return prediction


def save_model(model: LinearRegression, filepath: str) -> None:
    """
    Save the trained model to disk.
    
    Args:
        model (LinearRegression): Trained model
        filepath (str): Path to save the model
    """
    joblib.dump(model, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str) -> LinearRegression:
    """
    Load a trained model from disk.
    
    Args:
        filepath (str): Path to the saved model
    
    Returns:
        LinearRegression: Loaded model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from: {filepath}")
    return model


def print_model_summary(model: LinearRegression, metrics: Dict[str, float]) -> None:
    """
    Print a comprehensive summary of the model performance.
    
    Args:
        model (LinearRegression): Trained model
        metrics (Dict[str, float]): Evaluation metrics
    """
    coefficients = get_model_coefficients(model)
    
    print("=" * 60)
    print("MULTIPLE LINEAR REGRESSION MODEL SUMMARY")
    print("=" * 60)
    
    print("\nMODEL EQUATION:")
    print(f"LPA = {coefficients['CGPA_coefficient']:.4f} × CGPA + {coefficients['IQ_coefficient']:.4f} × IQ + {coefficients['intercept']:.4f}")
    
    print("\nMODEL COEFFICIENTS:")
    print(f"CGPA Coefficient: {coefficients['CGPA_coefficient']:.4f}")
    print(f"IQ Coefficient: {coefficients['IQ_coefficient']:.4f}")
    print(f"Intercept: {coefficients['intercept']:.4f}")
    
    print("\nEVALUATION METRICS:")
    print(f"Mean Absolute Error (MAE): {metrics['MAE']:.4f}")
    print(f"Mean Squared Error (MSE): {metrics['MSE']:.4f}")
    print(f"Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f}")
    print(f"R² Score: {metrics['R2_Score']:.4f}")
    
    print("\nINTERPRETATION:")
    if metrics['R2_Score'] > 0.8:
        print("Excellent model performance! The model explains >80% of the variance.")
    elif metrics['R2_Score'] > 0.6:
        print("Good model performance. The model explains >60% of the variance.")
    elif metrics['R2_Score'] > 0.4:
        print("Moderate model performance. Consider feature engineering.")
    else:
        print("Poor model performance. Model needs significant improvement.")
    
    print("=" * 60)


if __name__ == "__main__":
    # Test the model training functions
    from data_generator import generate_data
    
    # Generate sample data
    print("Generating synthetic data...")
    data = generate_data()
    
    # Split data
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(data)
    
    # Train model
    print("Training Multiple Linear Regression model...")
    model = train_model(X_train, y_train)
    
    # Evaluate model
    print("Evaluating model performance...")
    metrics, y_pred = evaluate_model(model, X_test, y_test)
    
    # Print summary
    print_model_summary(model, metrics)
    
    # Test prediction
    print(f"\nSAMPLE PREDICTION:")
    sample_cgpa, sample_iq = 8.5, 120
    predicted_lpa = predict_lpa(model, sample_cgpa, sample_iq)
    print(f"For CGPA={sample_cgpa} and IQ={sample_iq}, Predicted LPA: {predicted_lpa:.2f}")
