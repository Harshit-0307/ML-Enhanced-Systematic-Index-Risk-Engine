#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>

// Re-using our core math from Phase 1
double normalCDF(double x) {
    return 0.5 * std::erfc(-x * 0.7071067811865475);
}

struct Constituent {
    std::string ticker;
    double weight;
    double volatility;
};

class RiskAnalyzer {
public:
    std::vector<Constituent> portfolio;

    void loadComposition(std::string filename) {
        std::ifstream file(filename);
        std::string line, col;
        std::getline(file, line); // Skip header

        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::vector<std::string> row;
            while (std::getline(ss, col, ',')) row.push_back(col);
            // CSV columns: Ticker, Predicted_Return, Volatility, Weight
            portfolio.push_back({row[0], std::stod(row[3]), std::stod(row[2])});
        }
    }

    void runStressTest(int paths = 10000) {
        double horizon = 1.0; // 1 year
        double r = 0.05;
        std::vector<double> portfolio_returns;
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, 1.0);

        for (int i = 0; i < paths; ++i) {
            double path_return = 0;
            for (auto& stock : portfolio) {
                // GBM for each stock in the portfolio
                double drift = (r - 0.5 * stock.volatility * stock.volatility) * horizon;
                double diffusion = stock.volatility * std::sqrt(horizon) * dist(gen);
                path_return += stock.weight * (std::exp(drift + diffusion) - 1);
            }
            portfolio_returns.push_back(path_return);
        }

        std::sort(portfolio_returns.begin(), portfolio_returns.end());
        double var_95 = portfolio_returns[paths * 0.05];
        
        std::cout << "--- Index Risk Report ---" << std::endl;
        std::cout << "Constituents Loaded: " << portfolio.size() << std::endl;
        std::cout << "95% 1-Year Value at Risk (VaR): " << std::abs(var_95) * 100 << "%" << std::endl;
        
        // Black-Scholes Hedging Cost for the Index
        double avg_vol = 0;
        for(auto& s : portfolio) avg_vol += s.weight * s.volatility;
        
        // Price a 5% Out-of-the-money Put for protection
        double S = 100.0, K = 95.0, v = avg_vol, T = 1.0;
        double d1 = (std::log(S / K) + (r + v * v * 0.5) * T) / (v * std::sqrt(T));
        double d2 = d1 - v * std::sqrt(T);
        double put_price = K * std::exp(-r * T) * normalCDF(-d2) - S * normalCDF(-d1);
        
        std::cout << "Cost of 5% OTM Protective Put (Tail Hedge): " << put_price << " pts" << std::endl;
    }
};

int main() {
    RiskAnalyzer analyzer;
    analyzer.loadComposition("index_composition.csv");
    analyzer.runStressTest();
    return 0;
}