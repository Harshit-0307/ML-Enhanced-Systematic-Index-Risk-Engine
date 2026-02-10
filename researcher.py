import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1. Synthetic Data Generation (Mimicking Universe Management - JD 2)
def generate_synthetic_data(n_stocks=50, n_days=1000):
    np.random.seed(42)
    data = []
    
    for i in range(n_stocks):
        ticker = f"STK_{i}"
        # Simulate price paths
        prices = 100 * (1 + np.random.randn(n_days) * 0.02).cumprod()
        
        for t in range(20, n_days):
            # Feature 1: Momentum (5-day return)
            ret_5d = (prices[t] / prices[t-5]) - 1
            # Feature 2: Volatility (20-day rolling std)
            vol_20d = np.std(np.diff(prices[t-20:t]) / prices[t-20:t-1])
            # Feature 3: Simulated Fundamental (e.g., Value factor)
            fnd_factor = np.random.normal(0.5, 0.1) 
            
            if t + 5 < n_days:
                # Target: Forward 5-day return
                target = (prices[t+5] / prices[t]) - 1
                data.append([ticker, ret_5d, vol_20d, fnd_factor, target])
                
    return pd.DataFrame(data, columns=['Ticker', 'Momentum', 'Volatility', 'Fundamental', 'Target'])

# 2. Pipeline Execution
print("Generating Universe Data...")
df = generate_synthetic_data()

X = df[['Momentum', 'Volatility', 'Fundamental']]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. XGBoost Configuration (Analytics-based solution - JD 1)
print("Training XGBoost Alpha Model...")
model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.05,
    max_depth=5
)

model.fit(X_train, y_train)

# 4. Save and Validate
preds = model.predict(X_test)
print(f"Model Training Complete. RMSE: {np.sqrt(mean_squared_error(y_test, preds)):.5f}")

# Save the model for the Phase 3 Reconstitution process
model.save_model("alpha_model.json")
print("Model saved as alpha_model.json")