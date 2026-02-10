# ML-Enhanced-Systematic-Index-Risk-Engine

## Project Overview
This project is an end-to-end quantitative investment framework that automates the lifecycle of a **Synthetic "Smart-Beta" Index**. It integrates modern Machine Learning (XGBoost) for alpha generation with high-performance financial engineering (C++ & Black-Scholes) for risk management and stress testing.

The system is designed to fulfill the requirements of institutional Portfolio Construction Tools, including index reconstitution, rebalancing, and risk-model development.

## 🏗️ Architecture & Tech Stack
The engine is built on a hybrid architecture to balance researcher productivity with execution performance:

- **Python (3.10):** Handles "Universe Management," feature engineering, and ML model training.
- **XGBoost:** Powers the Alpha signal by predicting forward-looking stock returns.
- **C++ (14/17):** Executes the heavy computational "Risk Overlay," including Monte Carlo simulations and Black-Scholes Greek calculations.
- **Data Flow:** Research (Python) -> Model Export (JSON) -> Portfolio Composition (CSV) -> Risk Validation (C++).

## 🚀 Key Modules

### 1. Alpha Research & ML Pipeline (`researcher.py`)
- **Universe Management:** Mimics a Global Security Master by generating synthetic pricing and fundamental factor data.
- **Feature Engineering:** Calculates rolling Momentum and Volatility factors to serve as inputs for the "Quant Model".
- **XGBoost Regressor:** Trained to rank securities based on predicted 5-day forward returns.

### 2. Index Reconstitution Logic (`reconstitutor.py`)
- **Systematic Selection:** Implements a rule-based approach to select the Top 10 securities based on ML Alpha scores.
- **Portfolio Optimization:** Utilizes **Inverse-Volatility Weighting** to improve the index's risk-adjusted profile.
- **Backtest Preparation:** Generates an `index_composition.csv` for downstream risk validation.

### 3. High-Performance Risk Engine (`RiskEngine.cpp`)
- **Monte Carlo Simulator:** Generates 10,000 stochastic price paths via Geometric Brownian Motion (GBM) to validate index robustness.
- **Risk Metrics:** Calculates **95% Value at Risk (VaR)** to quantify potential tail-end losses.
- **Tail-Risk Hedging:** Implements a Black-Scholes library to price 5% OTM Protective Puts, providing an "Analytics-based solution" for institutional risk overlay.

## 📈 Sample Performance Metrics
Based on a 50-stock synthetic universe:
- **ML Model RMSE:** 0.04509
- **Index 1-Year VaR (95%):** ~4.67%
- **Cost of Portfolio Protection:** ~3.24 pts

## 🛠️ How to Run
1. **Train Model:** `python researcher.py`
2. **Reconstitute Index:** `python reconstitutor.py`
3. **Run Risk Analysis:** - Compile: `g++ RiskEngine.cpp -o RiskEngine`
   - Execute: `./RiskEngine`

---
*Developed as a demonstration of quantitative analyst competencies in Portfolio Construction, Risk Modeling, and Index Methodology.*