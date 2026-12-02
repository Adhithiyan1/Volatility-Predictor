import numpy as np


def calculate_rsi(series, window=14):
    """Relative Strength Index: momentum indicator on a 0-100 scale."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_features(df):
    """Add log returns, rolling volatility, and other features to the DataFrame.
    Also creates target_volatility (5-day forward volatility)."""
    df = df.copy()
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

    df['volatility_5d'] = df['log_return'].rolling(window=5).std()
    df['volatility_10d'] = df['log_return'].rolling(window=10).std()
    df['volatility_21d'] = df['log_return'].rolling(window=21).std()

    df['return_lag1'] = df['log_return'].shift(1)
    df['return_5d_mean'] = df['log_return'].rolling(window=5).mean()

    df['volume_change'] = df['Volume'].pct_change()
    df['volume_ma5'] = df['Volume'].rolling(window=5).mean()

    df['rsi_14'] = calculate_rsi(df['Close'])

    df['target_volatility'] = df['volatility_5d'].shift(-5)

    return df.dropna().reset_index(drop=True)


FEATURE_COLS = [
    'volatility_5d', 'volatility_10d', 'volatility_21d',
    'return_lag1', 'return_5d_mean',
    'volume_change', 'volume_ma5',
    'rsi_14'
]
TARGET_COL = 'target_volatility'