"""
Visualization Module for Multiple Linear Regression Project

This module contains functions to create various plots and visualizations
for the regression analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from typing import Tuple, Optional


def create_pairwise_plots(data: pd.DataFrame, save_path: Optional[str] = None) -> None:
    """
    Create pairwise scatter plots of CGPA vs LPA and IQ vs LPA.
    
    Args:
        data (pd.DataFrame): Dataset with CGPA, IQ, and LPA columns
        save_path (str, optional): Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # CGPA vs LPA
    axes[0].scatter(data['CGPA'], data['LPA'], alpha=0.7, color='blue')
    axes[0].set_xlabel('CGPA')
    axes[0].set_ylabel('LPA (Lakhs Per Annum)')
    axes[0].set_title('CGPA vs LPA')
    axes[0].grid(True, alpha=0.3)
    
    # Add trend line for CGPA vs LPA
    z = np.polyfit(data['CGPA'], data['LPA'], 1)
    p = np.poly1d(z)
    axes[0].plot(data['CGPA'], p(data['CGPA']), "r--", alpha=0.8)
    
    # IQ vs LPA
    axes[1].scatter(data['IQ'], data['LPA'], alpha=0.7, color='green')
    axes[1].set_xlabel('IQ')
    axes[1].set_ylabel('LPA (Lakhs Per Annum)')
    axes[1].set_title('IQ vs LPA')
    axes[1].grid(True, alpha=0.3)
    
    # Add trend line for IQ vs LPA
    z = np.polyfit(data['IQ'], data['LPA'], 1)
    p = np.poly1d(z)
    axes[1].plot(data['IQ'], p(data['IQ']), "r--", alpha=0.8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_3d_scatter_plot(data: pd.DataFrame, model: Optional[LinearRegression] = None) -> go.Figure:
    """
    Create an interactive 3D scatter plot using Plotly.
    
    Args:
        data (pd.DataFrame): Dataset with CGPA, IQ, and LPA columns
        model (LinearRegression, optional): Trained model to overlay regression plane
    
    Returns:
        go.Figure: Plotly figure object
    """
    # Create 3D scatter plot
    fig = go.Figure()
    
    # Add scatter points
    fig.add_trace(go.Scatter3d(
        x=data['CGPA'],
        y=data['IQ'],
        z=data['LPA'],
        mode='markers',
        marker=dict(
            size=5,
            color=data['LPA'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="LPA")
        ),
        text=[f'CGPA: {cgpa:.2f}<br>IQ: {iq:.0f}<br>LPA: {lpa:.2f}' 
              for cgpa, iq, lpa in zip(data['CGPA'], data['IQ'], data['LPA'])],
        hovertemplate='%{text}<extra></extra>',
        name='Data Points'
    ))
    
    # Add regression plane if model is provided
    if model is not None:
        # Create a mesh grid for the regression plane
        cgpa_range = np.linspace(data['CGPA'].min(), data['CGPA'].max(), 20)
        iq_range = np.linspace(data['IQ'].min(), data['IQ'].max(), 20)
        cgpa_mesh, iq_mesh = np.meshgrid(cgpa_range, iq_range)
        
        # Predict LPA values for the mesh
        mesh_points = np.column_stack([cgpa_mesh.ravel(), iq_mesh.ravel()])
        lpa_mesh = model.predict(mesh_points).reshape(cgpa_mesh.shape)
        
        # Add regression plane
        fig.add_trace(go.Surface(
            x=cgpa_mesh,
            y=iq_mesh,
            z=lpa_mesh,
            opacity=0.6,
            colorscale='Blues',
            showscale=False,
            name='Regression Plane'
        ))
    
    # Update layout
    fig.update_layout(
        title='3D Visualization: CGPA, IQ, and LPA Relationship',
        scene=dict(
            xaxis_title='CGPA',
            yaxis_title='IQ',
            zaxis_title='LPA (Lakhs Per Annum)',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=800,
        height=600
    )
    
    return fig


def create_correlation_heatmap(data: pd.DataFrame, save_path: Optional[str] = None) -> None:
    """
    Create a correlation heatmap of the dataset.
    
    Args:
        data (pd.DataFrame): Dataset to analyze
        save_path (str, optional): Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    correlation_matrix = data.corr()
    
    sns.heatmap(correlation_matrix, 
                annot=True, 
                cmap='coolwarm', 
                center=0,
                square=True,
                fmt='.3f')
    
    plt.title('Correlation Matrix: CGPA, IQ, and LPA')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot residuals to check model assumptions.
    
    Args:
        y_true (np.ndarray): True values
        y_pred (np.ndarray): Predicted values
        save_path (str, optional): Path to save the plot
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.7)
    axes[0].axhline(y=0, color='red', linestyle='--')
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Predicted Values')
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot for residuals
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot of Residuals')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


if __name__ == "__main__":
    # Test the visualization functions
    from data_generator import generate_data
    
    # Generate sample data
    data = generate_data()
    
    # Create visualizations
    print("Creating pairwise plots...")
    create_pairwise_plots(data)
    
    print("Creating correlation heatmap...")
    create_correlation_heatmap(data)
    
    print("Creating 3D scatter plot...")
    fig = create_3d_scatter_plot(data)
    fig.show()
