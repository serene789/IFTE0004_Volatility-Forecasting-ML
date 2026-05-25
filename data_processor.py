import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def build_har_features(filepath):
    """
    Reads the raw minute-level OHLCV data and constructs daily Realized Variance
    features based on the Heterogeneous Autoregressive (HAR) model framework.
    
    The HAR model uses three types of volatility predictors:
    - Daily (1-day): RV_Daily = σ²(t-1)
    - Weekly (5-day): RV_Weekly = mean(σ²(t-5:t-1))
    - Monthly (22-day): RV_Monthly = mean(σ²(t-22:t-1))
    
    Parameters:
    -----------
    filepath : str
        Path to raw minute-level OHLCV data file (comma-separated).
        Format: Date,Time,Open,High,Low,Close,Volume
        
    Returns:
    --------
    X : pandas.DataFrame
        Feature matrix (Daily, Weekly, Monthly RVs + Lagged Return).
        Shape: (n_samples, 4), Index: DatetimeIndex
    y : pandas.Series
        Target variable (Current day's Realized Variance).
    df_daily : pandas.DataFrame
        Complete daily-level dataframe (for inspection/plotting).
    """
    
    # ========== STEP 1: Load and Parse Minute-Level Data ==========
    try:
        df_min = pd.read_csv(filepath, header=None, 
                            names=['Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume'])
    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found: {filepath}")
    except Exception as e:
        raise ValueError(f"Error reading {filepath}: {str(e)}")
    
    # Validate that data is not empty
    if len(df_min) == 0:
        raise ValueError(f"Data file is empty: {filepath}")
    
    # Create proper DateTime index (avoiding Python date objects)
    try:
        df_min['DateTime'] = pd.to_datetime(df_min['Date'] + ' ' + df_min['Time'], 
                                            format='%m/%d/%Y %H:%M')
    except Exception as e:
        raise ValueError(f"DateTime parsing error: {str(e)}. Check date/time format.")
    
    # ========== STEP 2: Calculate Intraday Log Returns ==========
    # Note: First row will be NaN (no prior close for comparison)
    df_min['LogReturn'] = df_min.groupby('Date')['Close'].transform(
        lambda x: np.log(x / x.shift(1))
    )
    first_idx_of_day = df_min.groupby('Date').head(1).index
    df_min.loc[first_idx_of_day, 'LogReturn'] = np.nan
    
    # ========== STEP 3: Aggregate to Daily Level ==========
    # Group by date (extract date from DateTime index)
    df_min['DateOnly'] = df_min['DateTime'].dt.normalize()  # Proper pandas Timestamp
    
    # Calculate Daily Realized Variance: RV_t = Σ(r_i^2)
    daily_rv = df_min.groupby('DateOnly')['LogReturn'].apply(
        lambda x: (x ** 2).sum()
    ).reset_index()
    daily_rv.columns = ['Date', 'RV']
    
    # Calculate Daily Return: log(Close_last / Close_first)
    daily_ohlc = df_min.groupby('DateOnly')['Close'].agg(['first', 'last']).reset_index()
    daily_ohlc.columns = ['Date', 'Close_First', 'Close_Last']
    daily_ohlc['Return'] = np.log(daily_ohlc['Close_Last'] / daily_ohlc['Close_First'])
    
    # Merge RV and Return
    df_daily = daily_rv.merge(daily_ohlc[['Date', 'Return']], on='Date')
    df_daily.set_index('Date', inplace=True)
    df_daily = df_daily.sort_index()
    
    # ========== STEP 4: Construct HAR Features (Prevent Look-Ahead Bias) ==========
    # Critical: Use .shift(1) to ensure we only use past information
    df_daily['RV_Daily'] = df_daily['RV'].shift(1)  # Yesterday's RV
    df_daily['RV_Weekly'] = df_daily['RV'].shift(1).rolling(window=5, min_periods=1).mean()  # Past 5 days
    df_daily['RV_Monthly'] = df_daily['RV'].shift(1).rolling(window=22, min_periods=1).mean()  # Past 22 days
    
    # Optional: Lagged return to capture asymmetric volatility effects
    df_daily['Return_Lag1'] = df_daily['Return'].shift(1)
    
    # Target variable: current day's realized variance
    df_daily['Target_RV'] = df_daily['RV']
    
    # ========== STEP 5: Remove NaN and Prepare Feature/Target Matrices ==========
    df_daily = df_daily.dropna()
    
    # Check for data loss due to NaN removal
    if len(df_daily) == 0:
        raise ValueError("All data removed after NaN filtering. Check data quality.")
    
    # Isolate features (X) and target (y)
    feature_cols = ['RV_Daily', 'RV_Weekly', 'RV_Monthly']
    X = df_daily[feature_cols].copy()
    y = df_daily['Target_RV'].copy()
    
    return X, y, df_daily

# ============================================================================
# EXECUTION PIPELINE: Data Preprocessing for All Stocks
# ============================================================================
if __name__ == "__main__":
    stocks = ['AAPL', 'AMZN', 'JPM']
    
    print("\n" + "="*70)
    print("PHASE 1: DATA PREPROCESSING & FEATURE ENGINEERING (HAR-RV)")
    print("="*70)
    
    processed_stocks = {}
    failed_stocks = []
    
    for stock in stocks:
        try:
            filepath = f'data4rv/{stock}.txt'
            X, y, df_daily = build_har_features(filepath)
            processed_stocks[stock] = {'X': X, 'y': y, 'df': df_daily}
            
            # Compute summary statistics
            n_samples = X.shape[0]
            date_min = df_daily.index.min().date()
            date_max = df_daily.index.max().date()
            rv_mean = y.mean()
            rv_std = y.std()
            rv_min = y.min()
            rv_max = y.max()
            
            print(f"\n✓ {stock} processed successfully!")
            print(f"  • Samples: {n_samples} trading days")
            print(f"  • Date range: {date_min} → {date_max}")
            print(f"  • RV statistics: μ={rv_mean:.6f}, σ={rv_std:.6f}")
            print(f"  • RV range: [{rv_min:.6f}, {rv_max:.6f}]")
            
        except FileNotFoundError:
            print(f"\n✗ {stock}: File not found at data4rv/{stock}.txt")
            failed_stocks.append(stock)
        except ValueError as e:
            print(f"\n✗ {stock}: Validation error - {str(e)}")
            failed_stocks.append(stock)
        except Exception as e:
            print(f"\n✗ {stock}: Unexpected error - {str(e)}")
            failed_stocks.append(stock)
    
    # Summary
    print("\n" + "="*70)
    successful = len(processed_stocks)
    print(f"✓ Preprocessing complete: {successful}/{len(stocks)} stocks processed")
    if failed_stocks:
        print(f"⚠ Failed stocks: {', '.join(failed_stocks)}")
    print("="*70)
    print("\nFeature matrices ready for model training (Step 2).")
