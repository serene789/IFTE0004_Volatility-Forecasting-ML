# 📈 Realized Volatility Forecasting: HAR-RV vs. Machine Learning

## 🎯 Overview

This repository contains the Python implementation and empirical replication codebase for a comparative analysis of volatility forecasting models. It critically evaluates the predictive performance of the traditional Heterogeneous Autoregressive (HAR-RV) model against machine learning algorithms (Elastic Net, Random Forest) on equity market data.

This project explores whether highly parameterized machine learning models can consistently outperform traditional econometric benchmarks in low Signal-to-Noise Ratio (SNR) financial environments.

## 📊 Key Empirical Results

### 1. Performance Metrics (AMZN Out-of-Sample)

After rigorously scrubbing intraday noise and explicitly excluding overnight jumps, the linear baseline outperformed the ML models:

| Model                       |        RMSE        |        MAE        |   Q-LIKE Loss   |
| :-------------------------- | :----------------: | :----------------: | :-------------: |
| **HAR-RV (Baseline)** | **0.000167** | **0.000100** | **0.077** |
| Elastic Net                 |      0.000273      |      0.000167      |        -        |
| Random Forest               |      0.000175      |      0.000109      |      0.082      |

*Statistical Significance:* A Diebold-Mariano (DM) test yielded a **p-value of 0.0774 (p > 0.05)**, indicating that the Random Forest does not provide a statistically significant improvement over the HAR baseline.

### 2. Forecast Tracking

During high-stress volatility spikes, the HAR model closely tracks the realized variance trajectory, avoiding the local overfitting observed in the Random Forest predictions.

![AMZN Volatility Forecast](AMZN_hero_plot_clean.png)

### 3. ML Interpretability (SHAP)

SHAP value analysis reveals that while the Random Forest attempts to capture non-linear market shocks (assigning asymmetric weights to lagged variables), this extreme flexibility leads to reduced generalization on out-of-sample data.

![SHAP Summary Plot](AMZN_shap_summary.png)

## 🔬 Methodology & Engineering Rigor

The pipeline ensures strict econometric rigor and prevents forward-looking bias through:

- **Intraday Data Processing:** Aggregation of minute-level OHLCV data into daily Realized Variance (RV), with explicit exclusion of overnight price jumps.
- **Feature Engineering:** Strict adherence to the HAR formulation, utilizing Daily (Lag 1), Weekly (Lag 5), and Monthly (Lag 22) historical volatility components.
- **Validation Strategy:** Chronological train-test splits combined with in-sample `TimeSeriesSplit` cross-validation for hyperparameter tuning.

## 📁 Repository Structure

- `data_processor.py`: Data ingestion, cleansing, overnight return exclusion, and HAR feature construction.
- `model_trainer.py`: Model training pipeline, hyperparameter grid search, metric evaluation, and visualization generation.
- `data4rv/`: Directory for raw minute-level OHLCV text files (e.g., `AMZN.txt`).

## 🚀 Quick Start

**1. Clone the repository**

```bash
git clone [https://github.com/serene789/IFTE0004_Volatility-Forecasting-ML]
cd Volatility-Forecasting-ML
```

**2. Install dependencies**

```bash
pip install pandas numpy scikit-learn matplotlib shap statsmodelsgit
```

**3. Run the pipeline**

```bash
git clone [https://github.com/serene789/IFTE0004_Volatility-Forecasting-ML]
cd Volatility-Forecasting-ML
```
