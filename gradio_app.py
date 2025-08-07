"""
Gradio Web Application for Multiple Linear Regression Project

This module creates an interactive web application using Gradio to demonstrate
the multiple linear regression model for predicting LPA based on CGPA and IQ.
"""

import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from data_generator import generate_data
from model_trainer import split_data, train_model, evaluate_model, predict_lpa, get_model_coefficients
from visualizer import create_3d_scatter_plot
import io
import base64


# Global variables to store data and model
data = None
model = None
metrics = None


def initialize_model(n_samples=100, test_size=0.2, random_state=42):
    """Initialize the model with given parameters."""
    global data, model, metrics
    
    # Generate data
    data = generate_data(n_samples, random_state)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(data, test_size, random_state)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate model
    metrics, y_pred = evaluate_model(model, X_test, y_test)
    
    return data, model, metrics


def get_dataset_info():
    """Get dataset information as HTML."""
    if data is None:
        return "No dataset loaded. Please initialize the model first."
    
    html = f"""
    <div style="padding: 20px; border: 1px solid #ddd; border-radius: 10px; background-color: #f9f9f9;">
        <h3>📊 Dataset Information</h3>
        <p><strong>Total Samples:</strong> {len(data)}</p>
        <p><strong>Features:</strong> CGPA, IQ</p>
        <p><strong>Target:</strong> LPA (Lakhs Per Annum)</p>
        
        <h4>Summary Statistics:</h4>
        <table style="border-collapse: collapse; width: 100%;">
            <tr style="background-color: #e9e9e9;">
                <th style="border: 1px solid #ddd; padding: 8px;">Metric</th>
                <th style="border: 1px solid #ddd; padding: 8px;">CGPA</th>
                <th style="border: 1px solid #ddd; padding: 8px;">IQ</th>
                <th style="border: 1px solid #ddd; padding: 8px;">LPA</th>
            </tr>
            <tr>
                <td style="border: 1px solid #ddd; padding: 8px;"><strong>Mean</strong></td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['CGPA'].mean():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['IQ'].mean():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['LPA'].mean():.2f}</td>
            </tr>
            <tr>
                <td style="border: 1px solid #ddd; padding: 8px;"><strong>Std</strong></td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['CGPA'].std():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['IQ'].std():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['LPA'].std():.2f}</td>
            </tr>
            <tr>
                <td style="border: 1px solid #ddd; padding: 8px;"><strong>Min</strong></td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['CGPA'].min():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['IQ'].min():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['LPA'].min():.2f}</td>
            </tr>
            <tr>
                <td style="border: 1px solid #ddd; padding: 8px;"><strong>Max</strong></td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['CGPA'].max():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['IQ'].max():.2f}</td>
                <td style="border: 1px solid #ddd; padding: 8px;">{data['LPA'].max():.2f}</td>
            </tr>
        </table>
    </div>
    """
    
    return html


def get_model_performance():
    """Get model performance metrics as HTML."""
    if model is None or metrics is None:
        return "No model trained. Please initialize the model first."
    
    coefficients = get_model_coefficients(model)
    
    # Performance interpretation
    if metrics['R2_Score'] > 0.8:
        performance_text = "🎉 Excellent model performance! The model explains >80% of the variance."
        performance_color = "#d4edda"
    elif metrics['R2_Score'] > 0.6:
        performance_text = "✅ Good model performance. The model explains >60% of the variance."
        performance_color = "#d1ecf1"
    elif metrics['R2_Score'] > 0.4:
        performance_text = "⚠️ Moderate model performance. Consider feature engineering."
        performance_color = "#fff3cd"
    else:
        performance_text = "❌ Poor model performance. Model needs significant improvement."
        performance_color = "#f8d7da"
    
    html = f"""
    <div style="padding: 20px; border: 1px solid #ddd; border-radius: 10px; background-color: #f9f9f9;">
        <h3>🎯 Model Performance</h3>
        
        <h4>📐 Model Equation:</h4>
        <p style="font-size: 18px; font-weight: bold; color: #2c3e50;">
            LPA = {coefficients['CGPA_coefficient']:.4f} × CGPA + {coefficients['IQ_coefficient']:.4f} × IQ + {coefficients['intercept']:.4f}
        </p>
        
        <h4>📊 Evaluation Metrics:</h4>
        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;">
            <div style="background-color: #e3f2fd; padding: 15px; border-radius: 5px; text-align: center;">
                <h5>Mean Absolute Error</h5>
                <p style="font-size: 24px; font-weight: bold; color: #1976d2;">{metrics['MAE']:.4f}</p>
            </div>
            <div style="background-color: #f3e5f5; padding: 15px; border-radius: 5px; text-align: center;">
                <h5>Mean Squared Error</h5>
                <p style="font-size: 24px; font-weight: bold; color: #7b1fa2;">{metrics['MSE']:.4f}</p>
            </div>
            <div style="background-color: #e8f5e8; padding: 15px; border-radius: 5px; text-align: center;">
                <h5>R² Score</h5>
                <p style="font-size: 24px; font-weight: bold; color: #388e3c;">{metrics['R2_Score']:.4f}</p>
            </div>
            <div style="background-color: #fff3e0; padding: 15px; border-radius: 5px; text-align: center;">
                <h5>RMSE</h5>
                <p style="font-size: 24px; font-weight: bold; color: #f57c00;">{metrics['RMSE']:.4f}</p>
            </div>
        </div>
        
        <div style="margin-top: 20px; padding: 15px; background-color: {performance_color}; border-radius: 5px;">
            <h4>💡 Performance Interpretation:</h4>
            <p style="font-size: 16px; margin: 0;">{performance_text}</p>
        </div>
    </div>
    """
    
    return html


def make_prediction(cgpa, iq):
    """Make a prediction for given CGPA and IQ."""
    if model is None:
        return "Please initialize the model first.", ""
    
    predicted_lpa = predict_lpa(model, cgpa, iq)
    coefficients = get_model_coefficients(model)
    
    result = f"**Predicted LPA: ₹{predicted_lpa:.2f} Lakhs Per Annum**"
    
    breakdown = f"""
    **Calculation Breakdown:**
    • CGPA Contribution: {coefficients['CGPA_coefficient']:.4f} × {cgpa} = {coefficients['CGPA_coefficient'] * cgpa:.4f}
    • IQ Contribution: {coefficients['IQ_coefficient']:.4f} × {iq} = {coefficients['IQ_coefficient'] * iq:.4f}
    • Intercept: {coefficients['intercept']:.4f}
    • **Total: {predicted_lpa:.4f}**
    """
    
    return result, breakdown


def create_3d_plot():
    """Create 3D scatter plot."""
    if data is None or model is None:
        return None
    
    fig = create_3d_scatter_plot(data, model)
    return fig


def create_pairwise_plots():
    """Create pairwise scatter plots."""
    if data is None:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # CGPA vs LPA
    axes[0].scatter(data['CGPA'], data['LPA'], alpha=0.7, color='blue')
    axes[0].set_xlabel('CGPA')
    axes[0].set_ylabel('LPA (Lakhs Per Annum)')
    axes[0].set_title('CGPA vs LPA')
    axes[0].grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(data['CGPA'], data['LPA'], 1)
    p = np.poly1d(z)
    axes[0].plot(data['CGPA'], p(data['CGPA']), "r--", alpha=0.8)
    
    # IQ vs LPA
    axes[1].scatter(data['IQ'], data['LPA'], alpha=0.7, color='green')
    axes[1].set_xlabel('IQ')
    axes[1].set_ylabel('LPA (Lakhs Per Annum)')
    axes[1].set_title('IQ vs LPA')
    axes[1].grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(data['IQ'], data['LPA'], 1)
    p = np.poly1d(z)
    axes[1].plot(data['IQ'], p(data['IQ']), "r--", alpha=0.8)
    
    plt.tight_layout()
    return fig


def process_batch_file(file):
    """Process batch prediction file."""
    if file is None:
        return "No file uploaded.", None
    
    if model is None:
        return "Please initialize the model first.", None
    
    try:
        # Read the uploaded file
        df = pd.read_csv(file.name)
        
        if 'CGPA' not in df.columns or 'IQ' not in df.columns:
            return "Error: CSV file must contain 'CGPA' and 'IQ' columns.", None
        
        # Make predictions
        predictions = []
        for _, row in df.iterrows():
            pred = predict_lpa(model, row['CGPA'], row['IQ'])
            predictions.append(pred)
        
        df['Predicted_LPA'] = predictions
        
        # Save results to a temporary file
        output_path = "batch_predictions.csv"
        df.to_csv(output_path, index=False)
        
        return f"Successfully processed {len(df)} predictions!", output_path
    
    except Exception as e:
        return f"Error processing file: {str(e)}", None


def regenerate_data(n_samples, test_size, random_state):
    """Regenerate data and retrain model."""
    initialize_model(n_samples, test_size, random_state)
    
    dataset_info = get_dataset_info()
    performance_info = get_model_performance()
    plot_3d = create_3d_plot()
    plot_2d = create_pairwise_plots()
    
    return dataset_info, performance_info, plot_3d, plot_2d


# Initialize the model when the module is loaded
initialize_model()

# Create Gradio interface
def create_gradio_app():
    """Create and return the Gradio application."""
    
    with gr.Blocks(title="Multiple Linear Regression: LPA Predictor", theme=gr.themes.Soft()) as app:
        
        gr.Markdown("""
        # 📊 Multiple Linear Regression: LPA Predictor
        
        This application demonstrates **Multiple Linear Regression** to predict **LPA (Lakhs Per Annum)** 
        based on **CGPA** and **IQ** using a synthetic dataset.
        """)
        
        with gr.Tabs():
            
            # Dataset Tab
            with gr.TabItem("📈 Dataset"):
                with gr.Row():
                    with gr.Column(scale=2):
                        dataset_display = gr.HTML(value=get_dataset_info())
                        
                        if data is not None:
                            dataset_df = gr.Dataframe(value=data, label="Dataset Preview")
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### 🔧 Configuration")
                        n_samples = gr.Slider(50, 500, value=100, step=25, label="Number of Samples")
                        test_size = gr.Slider(0.1, 0.4, value=0.2, step=0.05, label="Test Size Ratio")
                        random_state = gr.Number(value=42, label="Random State")
                        
                        regenerate_btn = gr.Button("🔄 Generate New Dataset", variant="primary")
            
            # Model Performance Tab
            with gr.TabItem("🎯 Model Performance"):
                performance_display = gr.HTML(value=get_model_performance())
            
            # Predictions Tab
            with gr.TabItem("🔮 Predictions"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Single Prediction")
                        cgpa_input = gr.Slider(5.0, 10.0, value=8.0, step=0.1, label="CGPA")
                        iq_input = gr.Slider(80, 160, value=120, step=1, label="IQ")
                        predict_btn = gr.Button("🎯 Predict LPA", variant="primary")
                        
                        prediction_result = gr.Markdown()
                        prediction_breakdown = gr.Markdown()
                    
                    with gr.Column():
                        gr.Markdown("### Batch Predictions")
                        batch_file = gr.File(label="Upload CSV file with CGPA and IQ columns", file_types=[".csv"])
                        batch_result = gr.Textbox(label="Batch Processing Result")
                        batch_download = gr.File(label="Download Results")
            
            # Visualizations Tab
            with gr.TabItem("📊 Visualizations"):
                with gr.Row():
                    plot_3d = gr.Plot(value=create_3d_plot(), label="3D Interactive Plot")
                
                with gr.Row():
                    plot_2d = gr.Plot(value=create_pairwise_plots(), label="Pairwise Scatter Plots")
            
            # About Tab
            with gr.TabItem("ℹ️ About"):
                gr.Markdown("""
                ### 🎯 Purpose
                This application demonstrates **Multiple Linear Regression** for predicting salary (LPA) based on academic performance (CGPA) and intelligence (IQ).
                
                ### 📊 Dataset
                - **Synthetic dataset** with 100 samples (configurable)
                - **Features:** CGPA (5.0-10.0), IQ (80-160)
                - **Target:** LPA with linear relationship + Gaussian noise
                - **Relationship:** LPA = 2 × CGPA + 0.05 × IQ + noise
                
                ### 🔧 Model Details
                - **Algorithm:** Multiple Linear Regression (sklearn)
                - **Train/Test Split:** 80/20 (configurable)
                - **Evaluation Metrics:** MAE, MSE, RMSE, R²
                
                ### 📈 Features
                - Interactive 3D visualization with regression plane
                - Real-time predictions with input sliders
                - Batch prediction support via CSV upload
                - Comprehensive model evaluation
                - Downloadable results and datasets
                
                ### 🛠️ Technologies Used
                - **Python:** Core programming language
                - **Gradio:** Web application framework
                - **scikit-learn:** Machine learning library
                - **Plotly:** Interactive visualizations
                - **Pandas & NumPy:** Data manipulation
                - **Matplotlib:** Static plotting
                
                ### 📚 Educational Value
                This application is designed for learning purposes to understand:
                - Multiple Linear Regression concepts
                - Model evaluation techniques
                - Data visualization best practices
                - Interactive web application development
                
                ---
                **Created for educational purposes** | **Multiple Linear Regression Demo**
                """)
        
        # Event handlers
        predict_btn.click(
            fn=make_prediction,
            inputs=[cgpa_input, iq_input],
            outputs=[prediction_result, prediction_breakdown]
        )
        
        batch_file.change(
            fn=process_batch_file,
            inputs=[batch_file],
            outputs=[batch_result, batch_download]
        )
        
        regenerate_btn.click(
            fn=regenerate_data,
            inputs=[n_samples, test_size, random_state],
            outputs=[dataset_display, performance_display, plot_3d, plot_2d]
        )
    
    return app


if __name__ == "__main__":
    app = create_gradio_app()
    app.launch(share=True, debug=True)
