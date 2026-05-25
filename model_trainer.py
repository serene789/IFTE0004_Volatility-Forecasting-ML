import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import statsmodels.api as sm
import warnings
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Ignore standard convergence warnings during grid search
warnings.filterwarnings('ignore') 

# Import the feature engineering function from your previous script
# (Ensure data_processor.py is in the same directory)
from data_processor import build_har_features

def train_and_evaluate(X, y, stock_name):
    """
    Trains HAR, Elastic Net, and Random Forest models using TimeSeriesSplit 
    for hyperparameter tuning, and evaluates them on an out-of-sample test set.
    
    Parameters:
    -----------
    X : pandas.DataFrame
        The feature matrix.
    y : pandas.Series
        The target variable.
    stock_name : str
        Ticker symbol for logging purposes.
        
    Returns:
    --------
    predictions : dict
        Out-of-sample predictions for each model.
    y_test : pandas.Series
        The actual target values for the test set.
    metrics_df : pandas.DataFrame
        RMSE and MAE for each model.
    models : dict
        Trained model objects for later use (GridSearchCV objects).
    """
    print(f"\n--- Training models for {stock_name} ---")
    
    # STEP 1: Chronological Train-Test Split (70% Train, 30% Test)
    # Ensures no look-ahead bias in time series context
    split_idx = int(len(X) * 0.7)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # STEP 2: Define Time Series Cross-Validation (5 folds)
    # Critical for hyperparameter tuning without data leakage
    tscv = TimeSeriesSplit(n_splits=5)
    
    predictions = {}
    metrics = {}

    # ==================== MODEL 1: HAR-RV (Baseline OLS) ====================
    print("  → Fitting HAR-RV Baseline (Linear Regression)...")
    har_model = LinearRegression()
    har_model.fit(X_train, y_train)
    predictions['HAR'] = har_model.predict(X_test)

    # ==================== MODEL 2: Elastic Net (L1+L2 Regularization) ====================
    print("  → Fitting Elastic Net via Grid Search...")
    enet = ElasticNet(random_state=42, max_iter=5000)
    enet_params = {'alpha': [1e-5, 1e-4, 1e-3, 1e-2], 'l1_ratio': [0.1, 0.5, 0.9]}
    enet_grid = GridSearchCV(enet, enet_params, cv=tscv, scoring='neg_mean_squared_error')
    enet_grid.fit(X_train, y_train)
    predictions['ElasticNet'] = enet_grid.predict(X_test)
    print(f"    Best Elastic Net params: {enet_grid.best_params_}")

    # ==================== MODEL 3: Random Forest (Non-linear Tree Ensemble) ====================
    print("  → Fitting Random Forest via Grid Search (this may take a moment)...")
    rf = RandomForestRegressor(random_state=42)
    rf_params = {
        'n_estimators': [100, 200], 
        'max_depth': [3, 5, 7, None], 
        'min_samples_leaf': [1, 2, 5]
    }
    rf_grid = GridSearchCV(rf, rf_params, cv=tscv, scoring='neg_mean_squared_error', n_jobs=1)
    rf_grid.fit(X_train, y_train)
    predictions['RandomForest'] = rf_grid.predict(X_test)
    print(f"    Best RF params: {rf_grid.best_params_}")

    # STEP 3: Evaluate All Model Predictions
    for model_name, y_pred in predictions.items():
        # Clip predictions: prevent negative volatility (econometrically invalid)
        y_pred_clipped = np.maximum(y_pred, 1e-6) 
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred_clipped))
        mae = mean_absolute_error(y_test, y_pred_clipped)
        
        metrics[model_name] = {'RMSE': rmse, 'MAE': mae}
        
    metrics_df = pd.DataFrame(metrics).T
    print(f"\n[{stock_name}] Performance Metrics:")
    print(metrics_df.round(6))
    
    # Store model objects for later interpretation
    models = {'har': har_model, 'enet_grid': enet_grid, 'rf_grid': rf_grid}
    
    return predictions, y_test, metrics_df, models

# ============================================================================
# EXECUTION PIPELINE: Train all models across three stocks
# ============================================================================
if __name__ == "__main__":
    # PHASE 1: Data Loading and Model Training
    # --------
    base_path = '/Users/serene/Desktop/Individual Coursework/data4rv/'
    files = {
        'AAPL': base_path + 'AAPL.txt', 
        'AMZN': base_path + 'AMZN.txt', 
        'JPM': base_path + 'JPM.txt'
    }
    all_results = {}
    
    print("\n" + "="*70)
    print("PHASE 1: BASELINE MODEL TRAINING (HAR, Elastic Net, Random Forest)")
    print("="*70)
    
    for stock, filepath in files.items():
        try:
            X, y, _ = build_har_features(filepath)
            preds, y_test, metrics, models = train_and_evaluate(X, y, stock)
            
            # Store results for visualization and report generation
            all_results[stock] = {
                'predictions': preds,
                'y_test': y_test,
                'metrics': metrics,
                'models': models,  # Store trained models
                'X': X,
                'y': y
            }
        except FileNotFoundError:
            print(f"WARNING: Data file for {stock} not found at {filepath}. Skipping.")
        except Exception as e:
            print(f"ERROR processing {stock}: {str(e)}. Skipping.")

    print("\n" + "="*70)
    print("✓ All model training pipelines executed successfully.")
    print("="*70)
    
    # PHASE 2: Visualization & Feature Importance
    # --------
    print("\nPHASE 2: GENERATING VISUALIZATIONS & FEATURE ANALYSIS")
    print("="*70)

    # The Hero Plot: AMZN Realized Volatility Forecast (Zoomed in)
    target_stock = 'AMZN'
    if target_stock in all_results:
        preds = all_results[target_stock]['predictions']
        y_test_actual = all_results[target_stock]['y_test']

        plot_window = 150 
        dates = y_test_actual.index[-plot_window:] 

        plt.figure(figsize=(10, 5), dpi=150)
        plt.plot(dates, y_test_actual.values[-plot_window:], label='Actual RV', color='black', linewidth=1.5, alpha=0.8)
        plt.plot(dates, preds['HAR'][-plot_window:], label='HAR-RV (Baseline)', color='#2980b9', linestyle='--', linewidth=1.2)
        plt.plot(dates, preds['RandomForest'][-plot_window:], label='Random Forest', color='#c0392b', linestyle='-.', linewidth=1.5)

        plt.title(f'{target_stock} Realized Volatility Forecasting (Last {plot_window} Days)', fontsize=12, fontweight='bold')
        plt.xlabel('Date', fontsize=10)
        plt.ylabel('Realized Variance (RV)', fontsize=10)
        plt.legend(loc='upper left', frameon=True)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f'{target_stock}_hero_plot_clean.png')
        plt.show()

    # Random Forest Feature Importance
    print(f"\nExtracting Feature Importance for {target_stock}...")
        
    # Use the already-trained GridSearchCV model (avoid retraining)
    rf_grid = models['rf_grid']
    best_rf = rf_grid.best_estimator_
        
    importances = best_rf.feature_importances_
    feature_names = all_results[target_stock]['X'].columns
        
    # Sort by importance (descending)
    sorted_idx = np.argsort(importances)[::-1]
    importances_sorted = importances[sorted_idx]
    feature_names_sorted = feature_names[sorted_idx]
        
    # Create enhanced visualization
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    bars = ax.barh(feature_names_sorted, importances_sorted, color=['#2ecc71', '#3498db', '#e74c3c', '#f39c12'][:len(feature_names_sorted)], 
                        edgecolor='black', linewidth=1.2, alpha=0.85)
        
     # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, importances_sorted)):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.3f}', 
                   va='center', fontsize=10, fontweight='bold')
        
    ax.set_xlabel('Relative Importance', fontsize=11, fontweight='bold')
    ax.set_title(f'Random Forest Feature Importance: {target_stock}\n(Explaining RV Prediction)', 
                    fontsize=12, fontweight='bold', pad=15)
    ax.grid(axis='x', linestyle=':', alpha=0.5)
    ax.set_xlim(0, max(importances_sorted) * 1.15)
        
    plt.tight_layout()
    plt.savefig(f'{target_stock}_feature_importance.png', dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {target_stock}_feature_importance.png")
    plt.show()

    
    # PHASE 3: Advanced Econometric & ML Interpretability Analysis
    # --------
    print("\nPHASE 3: ADVANCED ECONOMETRIC & ML INTERPRETABILITY ANALYSIS")
    print("="*70)

    # ========== Sub-Section 3.1: Q-LIKE Loss & Diebold-Mariano Test ==========
    # Q-LIKE is the canonical loss for volatility forecasting (Patton, 2011)
    # DM test checks if prediction differences are statistically significant

    def qlike_loss(actual, pred):
        """
        Calculates the Q-LIKE loss function (Patton, 2011).
        Unlike MSE, Q-LIKE is asymmetric and heavily penalizes under-predictions.
        More robust to measurement error in volatility proxies.
        """
        # Prevent division by zero and mathematically invalid log(0)
        pred = np.maximum(pred, 1e-6) 
        actual = np.maximum(actual, 1e-6)
        return np.mean(actual / pred - np.log(actual / pred) - 1)

    def dm_test(actual, pred_base, pred_challenger):
        """
        Performs the Diebold-Mariano (DM) test with HAC standard errors.
        H0: Both models have equal forecast accuracy.
        """
        # Calculate the squared error loss differential
        e_base = (actual - pred_base)**2
        e_chall = (actual - pred_challenger)**2
        d = e_base - e_chall
        
        # Regress the differential on a constant to obtain HAC standard errors
        model = sm.OLS(d, np.ones_like(d))
        res = model.fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        
        return res.tvalues[0], res.pvalues[0]

    # Validate that analysis can proceed
    if 'AMZN' not in all_results:
        print("ERROR: AMZN results not found. Skipping advanced analysis.")
        print("="*70)
        exit(1)
    
    # Deep-dive analysis: Use AMZN (highest volatility, tech stock)
    target_stock = 'AMZN'
    y_actual = all_results[target_stock]['y_test']
    har_preds = all_results[target_stock]['predictions']['HAR']
    rf_preds = all_results[target_stock]['predictions']['RandomForest']

    # Compute Q-LIKE and DM Test
    qlike_har = qlike_loss(y_actual, har_preds)
    qlike_rf = qlike_loss(y_actual, rf_preds)
    dm_stat, dm_pval = dm_test(y_actual, har_preds, rf_preds)

    print(f"\n[{target_stock}] Advanced Econometric Metrics:")
    print(f"  HAR Q-LIKE Loss: {qlike_har:.6f}")
    print(f"  RF  Q-LIKE Loss: {qlike_rf:.6f}")
    print(f"  Diebold-Mariano Test (RF vs HAR): t-stat = {dm_stat:.4f}, p-value = {dm_pval:.4f}")
    if dm_pval < 0.05:
        print(f"  → Conclusion: Random Forest significantly outperforms HAR (p < 0.05)")
    else:
        print(f"  → Conclusion: Difference not statistically significant (p ≥ 0.05)")

    # ========== Sub-Section 3.2: SHAP Value Analysis (Model Interpretability) ==========
    print(f"\n  Generating SHAP Summary Plot for {target_stock}...")

    # Reload training data without data leakage
    X, y, _ = build_har_features(files[target_stock])
    split_idx = int(len(X) * 0.7)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    
    # Use the already-trained best RF model (avoid retraining)
    best_rf = all_results[target_stock]['models']['rf_grid'].best_estimator_
    
    # Calculate SHAP values
    explainer = shap.TreeExplainer(best_rf)
    shap_values = explainer.shap_values(X_train)
    
    # Save SHAP Summary Plot with improved styling
    plt.figure(figsize=(9, 5), dpi=150)
    shap.summary_plot(shap_values, X_train, show=False, title=None)
    plt.title(f'SHAP Values: Feature Impact on {target_stock} RV Prediction\n(Machine Learning Interpretability Analysis)', 
             fontsize=12, fontweight='bold', pad=20)
    plt.xlabel('SHAP Value (Impact on Model Output)', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'{target_stock}_shap_summary.png', dpi=200, bbox_inches='tight') 
    print(f"  ✓ Saved: {target_stock}_shap_summary.png")
    plt.show()

    # ========== Sub-Section 3.3: Out-of-Sample R-squared (Efficiency Metric) ==========
    def calculate_r2_oos(actual, pred_model, pred_benchmark):
        """
        Out-of-Sample R-squared: Positive = model better than benchmark.
        """
        mse_model = mean_squared_error(actual, pred_model)
        mse_bench = mean_squared_error(actual, pred_benchmark)
        return 1 - (mse_model / mse_bench)
    
    r2_oos_enet = calculate_r2_oos(y_actual, all_results[target_stock]['predictions']['ElasticNet'], har_preds)
    r2_oos_rf = calculate_r2_oos(y_actual, rf_preds, har_preds)
    
    print(f"\n[{target_stock}] Out-of-Sample R-squared (vs HAR Benchmark):")
    print(f"  Elastic Net:   {r2_oos_enet * 100:+.4f}%")
    print(f"  Random Forest: {r2_oos_rf * 100:+.4f}%")
    
    # Create a summary comparison visualization
    print(f"\n  Creating model comparison visualization...")
    stocks_list = list(all_results.keys())
    metrics_comparison = pd.DataFrame({
        stock: all_results[stock]['metrics'].loc['RandomForest'] - all_results[stock]['metrics'].loc['HAR']
        for stock in stocks_list
    }).T
    
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    x = np.arange(len(stocks_list))
    width = 0.35
    
    ax.bar(x - width/2, metrics_comparison['RMSE'], width, label='RMSE Improvement', 
           color='#27ae60', alpha=0.85, edgecolor='black', linewidth=1.2)
    ax.bar(x + width/2, metrics_comparison['MAE'], width, label='MAE Improvement', 
           color='#e67e22', alpha=0.85, edgecolor='black', linewidth=1.2)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.3)
    ax.set_ylabel('Improvement over HAR Baseline', fontsize=11, fontweight='bold')
    ax.set_title('Random Forest vs HAR-RV Baseline: Cross-Stock Performance\n(Negative = RF Better)', 
                 fontsize=12, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(stocks_list, fontsize=11, fontweight='bold')
    ax.legend(fontsize=10, frameon=True, fancybox=True)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('model_comparison_across_stocks.png', dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: model_comparison_across_stocks.png")
    plt.show()
    
    print("\n" + "="*70)
    print("✓ All advanced analyses completed successfully!")
    print("="*70)