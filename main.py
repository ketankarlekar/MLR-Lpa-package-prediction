"""
Main Module for Multiple Linear Regression Project

This is the main entry point that demonstrates the complete workflow
of the multiple linear regression project.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data_generator import generate_data, get_data_summary
from model_trainer import split_data, train_model, evaluate_model, print_model_summary, predict_lpa
from visualizer import create_pairwise_plots, create_3d_scatter_plot, create_correlation_heatmap, plot_residuals


def main():
    """
    Main function to run the complete Multiple Linear Regression workflow.
    """
    print("Multiple Linear Regression Project")
    print("=" * 60)
    
    # Step 1: Generate synthetic data
    print("\nStep 1: Generating Synthetic Dataset...")
    data = generate_data(n_samples=100, random_state=42)
    print(f"Generated dataset with {len(data)} samples")
    print("\nDataset Preview:")
    print(data.head())
    
    # Step 2: Data exploration
    print("\nStep 2: Data Exploration...")
    summary = get_data_summary(data)
    print(f"Dataset shape: {summary['shape']}")
    print(f"Columns: {summary['columns']}")
    print("\nCorrelation Matrix:")
    print(summary['correlations'])
    
    # Step 3: Data visualization
    print("\nStep 3: Creating Visualizations...")
    
    # Pairwise plots
    print("Creating pairwise scatter plots...")
    create_pairwise_plots(data)
    
    # Correlation heatmap
    print("Creating correlation heatmap...")
    create_correlation_heatmap(data)
    
    # Step 4: Model training and evaluation
    print("\nStep 4: Model Training and Evaluation...")
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(data, test_size=0.2, random_state=42)
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Train model
    print("Training Multiple Linear Regression model...")
    model = train_model(X_train, y_train)
    
    # Evaluate model
    print("Evaluating model performance...")
    metrics, y_pred = evaluate_model(model, X_test, y_test)
    
    # Print comprehensive summary
    print_model_summary(model, metrics)
    
    # Step 5: Advanced visualizations
    print("\nStep 5: Creating Advanced Visualizations...")
    
    # 3D scatter plot with regression plane
    print("Creating 3D interactive plot...")
    fig_3d = create_3d_scatter_plot(data, model)
    fig_3d.show()
    
    # Residuals analysis
    print("Creating residuals plot...")
    plot_residuals(y_test, y_pred)
    
    # Step 6: Sample predictions
    print("\nStep 6: Sample Predictions...")
    
    sample_cases = [
        (8.5, 120, "High CGPA, Average IQ"),
        (7.0, 140, "Average CGPA, High IQ"),
        (9.0, 150, "High CGPA, High IQ"),
        (6.0, 100, "Low CGPA, Low IQ"),
        (7.5, 125, "Average CGPA, Average IQ")
    ]
    
    print("Sample Predictions:")
    print("-" * 50)
    for cgpa, iq, description in sample_cases:
        predicted_lpa = predict_lpa(model, cgpa, iq)
        print(f"{description:25} | CGPA: {cgpa:4.1f} | IQ: {iq:3d} | Predicted LPA: {predicted_lpa:6.2f}")
    
    # Step 7: Model insights
    print("\nStep 7: Model Insights...")
    from model_trainer import get_model_coefficients
    coefficients = get_model_coefficients(model)
    
    print("Key Insights:")
    print(f"• Each unit increase in CGPA increases LPA by {coefficients['CGPA_coefficient']:.2f} lakhs")
    print(f"• Each unit increase in IQ increases LPA by {coefficients['IQ_coefficient']:.4f} lakhs")
    print(f"• CGPA has {'higher' if abs(coefficients['CGPA_coefficient']) > abs(coefficients['IQ_coefficient']) else 'lower'} impact than IQ on salary")
    
    # Correlation insights
    cgpa_lpa_corr = data['CGPA'].corr(data['LPA'])
    iq_lpa_corr = data['IQ'].corr(data['LPA'])
    
    print(f"• CGPA-LPA correlation: {cgpa_lpa_corr:.3f}")
    print(f"• IQ-LPA correlation: {iq_lpa_corr:.3f}")
    
    print("\nAnalysis Complete!")
    print("=" * 60)
    
    # Step 8: Save model and data
    print("\nStep 8: Saving Results...")
    
    # Save dataset
    data.to_csv('synthetic_dataset.csv', index=False)
    print("Dataset saved as 'synthetic_dataset.csv'")
    
    # Save model
    from model_trainer import save_model
    save_model(model, 'trained_model.pkl')
    
    # Save predictions
    test_results = pd.DataFrame({
        'CGPA': X_test[:, 0],
        'IQ': X_test[:, 1],
        'Actual_LPA': y_test,
        'Predicted_LPA': y_pred,
        'Residual': y_test - y_pred
    })
    test_results.to_csv('test_predictions.csv', index=False)
    print("Test predictions saved as 'test_predictions.csv'")
    
    print("\nReady to launch web applications!")
    print("Run 'streamlit run streamlit_app.py' for Streamlit app")
    print("Run 'python gradio_app.py' for Gradio app")


if __name__ == "__main__":
    main()
