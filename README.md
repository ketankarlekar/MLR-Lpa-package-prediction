# 📊 Multiple Linear Regression: LPA Predictor

A comprehensive educational project demonstrating **Multiple Linear Regression** to predict **LPA (Lakhs Per Annum)** based on **CGPA** and **IQ** using synthetic data.

## 🎯 Project Overview

This project provides a complete implementation of multiple linear regression with:
- Synthetic dataset generation
- Interactive data visualizations
- Model training and evaluation
- Web applications (Streamlit & Gradio)
- Comprehensive analysis and insights

## 📁 Project Structure

```
MLR/
├── data_generator.py      # Synthetic data generation
├── model_trainer.py       # Model training and evaluation
├── visualizer.py         # Data visualization functions
├── streamlit_app.py      # Streamlit web application
├── gradio_app.py         # Gradio web application
├── main.py              # Main workflow demonstration
├── requirements.txt     # Python dependencies
└── README.md           # Project documentation
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd MLR

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Complete Analysis

```bash
python main.py
```

This will:
- Generate synthetic dataset (100 samples)
- Create visualizations (scatter plots, 3D plot, correlation heatmap)
- Train and evaluate the model
- Display comprehensive results
- Save outputs (dataset, model, predictions)

### 3. Launch Web Applications

#### Streamlit App (Recommended)
```bash
streamlit run streamlit_app.py
```

#### Gradio App
```bash
python gradio_app.py
```

## 📊 Dataset Details

### Synthetic Data Generation
- **Samples**: 100 (configurable)
- **Features**: 
  - `CGPA`: Float values between 5.0 and 10.0
  - `IQ`: Float values between 80 and 160
- **Target**: 
  - `LPA`: Linearly dependent on CGPA and IQ with Gaussian noise
  - **Relationship**: `LPA = 2 × CGPA + 0.05 × IQ + noise`

### Data Characteristics
- **Train/Test Split**: 80/20
- **Noise**: Gaussian with standard deviation = 1
- **Correlations**: Strong positive correlation between features and target

## 🤖 Model Details

### Algorithm
- **Multiple Linear Regression** using scikit-learn
- **Features**: CGPA, IQ
- **Target**: LPA (Lakhs Per Annum)

### Evaluation Metrics
- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **R² Score** (Coefficient of Determination)

### Expected Performance
- **R² Score**: ~0.95+ (due to synthetic linear relationship)
- **MAE**: ~0.8-1.2 (depending on noise level)

## 📈 Visualizations

### 1. Pairwise Scatter Plots
- CGPA vs LPA with trend line
- IQ vs LPA with trend line

### 2. Interactive 3D Visualization
- 3D scatter plot of CGPA, IQ, and LPA
- Regression plane overlay
- Interactive Plotly visualization

### 3. Correlation Heatmap
- Feature correlation matrix
- Color-coded correlation strengths

### 4. Residuals Analysis
- Residuals vs Predicted values
- Q-Q plot for normality check

## 🌐 Web Applications

### Streamlit App Features
- **Dataset Tab**: View and download dataset, configure parameters
- **Model Performance Tab**: Metrics, equation, residuals analysis
- **Predictions Tab**: Single predictions, batch processing via CSV
- **Visualizations Tab**: Interactive 3D plot, scatter plots, heatmaps
- **About Tab**: Comprehensive project information

### Gradio App Features
- Similar functionality to Streamlit
- Alternative interface with Gradio components
- Batch prediction support
- Interactive visualizations

## 🔧 Module Functions

### `data_generator.py`
- `generate_data()`: Create synthetic dataset
- `get_data_summary()`: Dataset statistics

### `model_trainer.py`
- `split_data()`: Train/test split
- `train_model()`: Train linear regression
- `evaluate_model()`: Calculate metrics
- `predict_lpa()`: Make predictions
- `print_model_summary()`: Comprehensive results

### `visualizer.py`
- `create_pairwise_plots()`: 2D scatter plots
- `create_3d_scatter_plot()`: Interactive 3D visualization
- `create_correlation_heatmap()`: Correlation matrix
- `plot_residuals()`: Residuals analysis

## 📚 Educational Value

This project demonstrates:

### Machine Learning Concepts
- **Multiple Linear Regression**
- **Train/Test Split**
- **Model Evaluation Metrics**
- **Overfitting vs Underfitting**

### Data Science Workflow
- **Data Generation**
- **Exploratory Data Analysis**
- **Model Training**
- **Model Evaluation**
- **Results Interpretation**

### Programming Best Practices
- **Modular Code Structure**
- **Comprehensive Documentation**
- **Error Handling**
- **Code Reusability**

### Visualization Techniques
- **Static Plots (Matplotlib/Seaborn)**
- **Interactive Plots (Plotly)**
- **Web Applications (Streamlit/Gradio)**

## 🎓 Learning Outcomes

After working with this project, you will understand:

1. **Multiple Linear Regression Theory**
   - Mathematical foundation
   - Assumptions and limitations
   - Interpretation of coefficients

2. **Model Evaluation**
   - Different evaluation metrics
   - When to use each metric
   - Model performance interpretation

3. **Data Visualization**
   - Effective plotting techniques
   - Interactive visualizations
   - Residuals analysis

4. **Web Application Development**
   - Streamlit framework
   - Gradio framework
   - User interface design

5. **Python Programming**
   - Object-oriented programming
   - Module organization
   - Documentation practices

## 🔍 Sample Usage

### Basic Prediction
```python
from data_generator import generate_data
from model_trainer import split_data, train_model, predict_lpa

# Generate data and train model
data = generate_data()
X_train, X_test, y_train, y_test = split_data(data)
model = train_model(X_train, y_train)

# Make prediction
predicted_lpa = predict_lpa(model, cgpa=8.5, iq=120)
print(f"Predicted LPA: ₹{predicted_lpa:.2f} lakhs")
```

### Custom Visualization
```python
from visualizer import create_3d_scatter_plot

# Create interactive 3D plot
fig = create_3d_scatter_plot(data, model)
fig.show()
```

## 📊 Expected Results

### Model Equation (Approximate)
```
LPA = 2.0000 × CGPA + 0.0500 × IQ + 0.0000
```

### Performance Metrics (Typical)
- **MAE**: ~1.0
- **MSE**: ~1.5
- **R² Score**: ~0.95
- **RMSE**: ~1.2

## 🛠️ Customization

### Modify Data Generation
```python
# Change dataset parameters
data = generate_data(
    n_samples=200,      # More samples
    random_state=123    # Different random seed
)
```

### Adjust Model Parameters
```python
# Different train/test split
X_train, X_test, y_train, y_test = split_data(
    data, 
    test_size=0.3,      # 70/30 split
    random_state=456
)
```

## 🚨 Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install -r requirements.txt
   ```

2. **Streamlit Port Issues**
   ```bash
   streamlit run streamlit_app.py --server.port 8502
   ```

3. **Plotly Display Issues**
   - Ensure browser allows JavaScript
   - Try different browser if plots don't render

### Performance Optimization
- For large datasets (>1000 samples), consider:
  - Reducing visualization complexity
  - Using data sampling for plots
  - Implementing caching

## 🤝 Contributing

This is an educational project. Suggestions for improvements:
- Additional regression algorithms
- More sophisticated visualizations
- Enhanced web app features
- Additional evaluation metrics

## 📄 License

This project is created for educational purposes. Feel free to use and modify for learning.

## 🙏 Acknowledgments

- **scikit-learn**: Machine learning library
- **Streamlit**: Web app framework
- **Gradio**: Alternative web app framework
- **Plotly**: Interactive visualizations
- **Matplotlib/Seaborn**: Static visualizations

---

**Created for educational purposes** | **Multiple Linear Regression Demo**

For questions or suggestions, please refer to the code comments and documentation within each module.
