from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def get_baseline_prediction(test_df):
    """Naive baseline: predict next 5-day volatility = current 5-day volatility."""
    return test_df['volatility_5d']


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, max_depth=5, min_samples_leaf=10, n_estimators=200):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model