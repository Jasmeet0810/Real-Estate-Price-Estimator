# 🏡 Real Estate Price Prediction using Linear Regression

This project demonstrates a basic linear regression model built with **scikit-learn** to predict house prices based on features like square footage and number of rooms. The model achieves near-perfect performance on synthetic data and includes data visualization, correlation analysis, training/testing, and prediction.

---

## 📌 Features

- Predicts house price from:
  - `square_footage`
  - `num_rooms`
- Generates a synthetic dataset and saves it as a CSV
- Includes:
  - Data visualization (pair plots, heatmaps)
  - Train-test split and evaluation
  - Metrics: MSE, RMSE, MAE, R² Score
  - Actual vs Predicted price plot
- Built using: `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

## 🚀 Getting Started

### 1. Clone the Repository
git clone https://github.com/yourusername/real-estate-price-prediction.git
cd real-estate-price-prediction

2. Install Dependencies
pip install -r requirements.txt

4. Run the Notebook
Use Jupyter or Google Colab to open:
real_estate_price_model.ipynb

📊 Example Output
Model Coefficients: [200.0, ≈0] (price grows linearly with square footage)
Metrics:
R² Score: 1.00
MSE / RMSE / MAE: 0.00 (on clean synthetic data)

Prediction:
Predicted price for 2100 sqft, 4 rooms: $420,000

📈 Visualizations
Pair plots to explore feature relationships
Correlation heatmap
Actual vs Predicted Price Scatter Plot

📬 Contact
For questions, feel free to open an issue or reach out via GitHub.
