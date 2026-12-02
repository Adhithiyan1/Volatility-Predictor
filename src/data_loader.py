import os
import pandas as pd


def load_stock_data(csv_path):
    """Load a NIFTY-50 stock CSV and return a cleaned, sorted DataFrame."""
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    return df


def load_or_build_features(raw_csv_path, processed_csv_path, force_rebuild=False):
    """Load processed features if they exist, otherwise build and save them."""
    from src.features import add_features

    if os.path.exists(processed_csv_path) and not force_rebuild:
        df = pd.read_csv(processed_csv_path)
        df['Date'] = pd.to_datetime(df['Date'])
        return df

    df = load_stock_data(raw_csv_path)
    df = add_features(df)
    df.to_csv(processed_csv_path, index=False)
    return df