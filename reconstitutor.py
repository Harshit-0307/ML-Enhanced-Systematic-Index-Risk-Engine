import pandas as pd
import numpy as np
import xgboost as xgb

# 1. Load the Model and the Universe Data
model = xgb.XGBRegressor()
model.load_model("alpha_model.json")

def reconstitute_index(current_market_data):
    """
    Simulates the Index Reconstitution process (JD 2)
    """
    # Prepare features for the model
    features = current_market_data[['Momentum', 'Volatility', 'Fundamental']]
    
    # Predict forward returns (Alpha scores)
    current_market_data['Predicted_Return'] = model.predict(features)
    
    # Selection: Filter for Top 10 Stocks (Reconstitution)
    top_stocks = current_market_data.nlargest(10, 'Predicted_Return').copy()
    
    # Weighting: Inverse Volatility Weighting (Risk Model Enhancement - JD 1)
    # Weight_i = (1/Vol_i) / Sum(1/Vol_j)
    top_stocks['Inv_Vol'] = 1.0 / top_stocks['Volatility']
    total_inv_vol = top_stocks['Inv_Vol'].sum()
    top_stocks['Weight'] = top_stocks['Inv_Vol'] / total_inv_vol
    
    return top_stocks[['Ticker', 'Predicted_Return', 'Volatility', 'Weight']]

# 2. Simulate "New" Market Data (The Rebalancing Date)
# In a real scenario, this would be your live SQL/API feed.
np.random.seed(99)
sample_universe = pd.DataFrame({
    'Ticker': [f'STK_{i}' for i in range(50)],
    'Momentum': np.random.uniform(-0.05, 0.05, 50),
    'Volatility': np.random.uniform(0.1, 0.3, 50),
    'Fundamental': np.random.uniform(0.4, 0.6, 50)
})

# 3. Execute Reconstitution
new_index_composition = reconstitute_index(sample_universe)

print("--- New Index Reconstitution Results ---")
print(new_index_composition)
print(f"\nTotal Portfolio Weight: {new_index_composition['Weight'].sum():.2f}")

# Save the composition for Phase 4 (Stress Testing in C++)
new_index_composition.to_csv("index_composition.csv", index=False)
print("\nIndex composition saved to index_composition.csv")