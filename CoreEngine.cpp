#define _USE_MATH_DEFINES // Necessary for some compilers to see M_SQRT1_2
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>

// Industry Tip: If M_SQRT1_2 still fails, we define it manually
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

// Standard Normal CDF approximation using erfc
double normalCDF(double x) {
    return 0.5 * std::erfc(-x * M_SQRT1_2);
}

class BlackScholes {
public:
    double S, K, T, r, v;

    BlackScholes(double s, double k, double t, double rate, double vol) 
        : S(s), K(k), T(t), r(rate), v(vol) {}

    double calculate_call() {
        double d1 = (std::log(S / K) + (r + v * v * 0.5) * T) / (v * std::sqrt(T));
        double d2 = d1 - v * std::sqrt(T);
        return S * normalCDF(d1) - K * std::exp(-r * T) * normalCDF(d2);
    }

    double delta() {
        double d1 = (std::log(S / K) + (r + v * v * 0.5) * T) / (v * std::sqrt(T));
        return normalCDF(d1);
    }
};

class MonteCarloSimulator {
public:
    double S0, r, sigma, T;
    int steps, paths;

    MonteCarloSimulator(double s, double rate, double vol, double time, int st, int p)
        : S0(s), r(rate), sigma(vol), T(time), steps(st), paths(p) {}

    std::vector<std::vector<double>> generate_paths() {
        std::vector<std::vector<double>> all_paths(paths, std::vector<double>(steps));
        double dt = T / steps;
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, 1.0);

        for (int i = 0; i < paths; ++i) {
            double current_S = S0;
            for (int j = 0; j < steps; ++j) {
                // GBM: dS = r*S*dt + sigma*S*dWt
                double drift = (r - 0.5 * sigma * sigma) * dt;
                double diffusion = sigma * std::sqrt(dt) * dist(gen);
                current_S *= std::exp(drift + diffusion);
                all_paths[i][j] = current_S;
            }
        }
        return all_paths;
    }
};

int main() {
    BlackScholes option(100.0, 105.0, 1.0, 0.05, 0.2);
    std::cout << "--- Validation ---" << std::endl;
    std::cout << "BS Call Price: " << option.calculate_call() << std::endl;
    std::cout << "BS Delta: " << option.delta() << std::endl;

    MonteCarloSimulator mc(100.0, 0.05, 0.2, 1.0, 252, 1000);
    auto paths = mc.generate_paths();
    std::cout << "Simulated 1000 paths for 252 steps." << std::endl;
    
    return 0;
}