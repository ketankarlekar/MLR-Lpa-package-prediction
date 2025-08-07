"""
Streamlit Web Application for Multiple Linear Regression Project

This module creates an interactive web application using Streamlit to demonstrate
the multiple linear regression model for predicting LPA based on CGPA and IQ.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from data_generator import generate_data
from model_trainer import split_data, train_model, evaluate_model, predict_lpa, get_model_coefficients
from visualizer import create_3d_scatter_plot, create_pairwise_plots
import matplotlib.pyplot as plt


def main():
    """Main function to run the Streamlit app."""
    
    # Page configuration
    st.set_page_config(
        page_title="Multiple Linear Regression: LPA Predictor",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title and description
    st.title("📊 Multiple Linear Regression: LPA Predictor")
    st.markdown("""
    This application demonstrates **Multiple Linear Regression** to predict **LPA (Lakhs Per Annum)** 
    based on **CGPA** and **IQ** using a synthetic dataset.
    """)
    
    # Sidebar for parameters
    st.sidebar.header("🔧 Configuration")
    n_samples = st.sidebar.slider("Number of Samples", 50, 500, 100, 25)
    test_size = st.sidebar.slider("Test Size Ratio", 0.1, 0.4, 0.2, 0.05)
    random_state = st.sidebar.number_input("Random State", 1, 100, 42)
    
    # Generate data button
    if st.sidebar.button("🔄 Generate New Dataset"):
        st.session_state.data_generated = False
    
    # Initialize session state
    if 'data_generated' not in st.session_state:
        st.session_state.data_generated = False
    
    # Generate and cache data
    @st.cache_data
    def get_data_and_model(n_samples, test_size, random_state):
        # Generate data
        data = generate_data(n_samples, random_state)
        
        # Split data
        X_train, X_test, y_train, y_test = split_data(data, test_size, random_state)
        
        # Train model
        model = train_model(X_train, y_train)
        
        # Evaluate model
        metrics, y_pred = evaluate_model(model, X_test, y_test)
        
        return data, model, metrics, X_test, y_test, y_pred
    
    # Get data and model
    data, model, metrics, X_test, y_test, y_pred = get_data_and_model(n_samples, test_size, random_state)
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Dataset", "🎯 Model Performance", "🔮 Predictions", "📊 Visualizations", "ℹ️ About"])
    
    with tab1:
        st.header("📈 Generated Dataset")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Dataset Preview")
            st.dataframe(data, use_container_width=True)
            
            # Download button for dataset
            csv = data.to_csv(index=False)
            st.download_button(
                label="📥 Download Dataset as CSV",
                data=csv,
                file_name="mlr_dataset.csv",
                mime="text/csv"
            )
        
        with col2:
            st.subheader("Dataset Statistics")
            st.write(f"**Total Samples:** {len(data)}")
            st.write(f"**Features:** CGPA, IQ")
            st.write(f"**Target:** LPA")
            st.write(f"**Train Size:** {len(data) - len(X_test)}")
            st.write(f"**Test Size:** {len(X_test)}")
            
            st.subheader("Summary Statistics")
            st.dataframe(data.describe())
    
    with tab2:
        st.header("🎯 Model Performance")
        
        # Model equation
        coefficients = get_model_coefficients(model)
        st.subheader("📐 Model Equation")
        st.latex(f"LPA = {coefficients['CGPA_coefficient']:.4f} \\times CGPA + {coefficients['IQ_coefficient']:.4f} \\times IQ + {coefficients['intercept']:.4f}")
        
        # Metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean Absolute Error", f"{metrics['MAE']:.4f}")
        
        with col2:
            st.metric("Mean Squared Error", f"{metrics['MSE']:.4f}")
        
        with col3:
            st.metric("R² Score", f"{metrics['R2_Score']:.4f}")
        
        with col4:
            st.metric("RMSE", f"{metrics['RMSE']:.4f}")
        
        # Performance interpretation
        st.subheader("📊 Performance Interpretation")
        if metrics['R2_Score'] > 0.8:
            st.success("🎉 Excellent model performance! The model explains >80% of the variance.")
        elif metrics['R2_Score'] > 0.6:
            st.info("✅ Good model performance. The model explains >60% of the variance.")
        elif metrics['R2_Score'] > 0.4:
            st.warning("⚠️ Moderate model performance. Consider feature engineering.")
        else:
            st.error("❌ Poor model performance. Model needs significant improvement.")
        
        # Residuals plot
        st.subheader("📈 Residuals Analysis")
        residuals = y_test - y_pred
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_pred, residuals, alpha=0.7)
        ax.axhline(y=0, color='red', linestyle='--')
        ax.set_xlabel('Predicted Values')
        ax.set_ylabel('Residuals')
        ax.set_title('Residuals vs Predicted Values')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with tab3:
        st.header("🔮 Make Predictions")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Input Parameters")
            
            # Input sliders
            cgpa_input = st.slider(
                "CGPA", 
                min_value=5.0, 
                max_value=10.0, 
                value=8.0, 
                step=0.1,
                help="Cumulative Grade Point Average (5.0 - 10.0)"
            )
            
            iq_input = st.slider(
                "IQ", 
                min_value=80, 
                max_value=160, 
                value=120, 
                step=1,
                help="Intelligence Quotient (80 - 160)"
            )
            
            # Predict button
            if st.button("🎯 Predict LPA", type="primary"):
                predicted_lpa = predict_lpa(model, cgpa_input, iq_input)
                
                st.success(f"**Predicted LPA: ₹{predicted_lpa:.2f} Lakhs Per Annum**")
                
                # Show calculation breakdown
                st.info(f"""
                **Calculation Breakdown:**
                - CGPA Contribution: {coefficients['CGPA_coefficient']:.4f} × {cgpa_input} = {coefficients['CGPA_coefficient'] * cgpa_input:.4f}
                - IQ Contribution: {coefficients['IQ_coefficient']:.4f} × {iq_input} = {coefficients['IQ_coefficient'] * iq_input:.4f}
                - Intercept: {coefficients['intercept']:.4f}
                - **Total: {predicted_lpa:.4f}**
                """)
        
        with col2:
            st.subheader("Batch Predictions")
            st.write("Upload a CSV file with CGPA and IQ columns for batch predictions.")
            
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
            
            if uploaded_file is not None:
                try:
                    batch_data = pd.read_csv(uploaded_file)
                    
                    if 'CGPA' in batch_data.columns and 'IQ' in batch_data.columns:
                        # Make predictions
                        batch_predictions = []
                        for _, row in batch_data.iterrows():
                            pred = predict_lpa(model, row['CGPA'], row['IQ'])
                            batch_predictions.append(pred)
                        
                        batch_data['Predicted_LPA'] = batch_predictions
                        
                        st.subheader("Batch Prediction Results")
                        st.dataframe(batch_data)
                        
                        # Download results
                        csv_results = batch_data.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results",
                            data=csv_results,
                            file_name="batch_predictions.csv",
                            mime="text/csv"
                        )
                    else:
                        st.error("CSV file must contain 'CGPA' and 'IQ' columns.")
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
    
    with tab4:
        st.header("📊 Data Visualizations")
        
        # 3D Scatter Plot
        st.subheader("🌐 Interactive 3D Visualization")
        fig_3d = create_3d_scatter_plot(data, model)
        st.plotly_chart(fig_3d, use_container_width=True)
        
        # Pairwise plots
        st.subheader("📈 Pairwise Scatter Plots")
        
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
        st.pyplot(fig)
        
        # Correlation heatmap
        st.subheader("🔥 Correlation Heatmap")
        correlation_matrix = data.corr()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
        
        # Add text annotations
        for i in range(len(correlation_matrix.columns)):
            for j in range(len(correlation_matrix.columns)):
                text = ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.3f}',
                             ha="center", va="center", color="black", fontweight="bold")
        
        ax.set_xticks(range(len(correlation_matrix.columns)))
        ax.set_yticks(range(len(correlation_matrix.columns)))
        ax.set_xticklabels(correlation_matrix.columns)
        ax.set_yticklabels(correlation_matrix.columns)
        ax.set_title('Correlation Matrix: CGPA, IQ, and LPA')
        
        plt.colorbar(im)
        st.pyplot(fig)
    
    with tab5:
        st.header("ℹ️ About This Application")
        
        st.markdown("""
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
        - **Streamlit:** Web application framework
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


if __name__ == "__main__":
    main()
