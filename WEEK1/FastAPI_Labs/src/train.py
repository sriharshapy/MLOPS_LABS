from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np
from data import load_data, split_data

def fit_model(X_train, y_train):
    """
    Train a Random Forest Regressor and save the model to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values (house prices).
    """
    rf_regressor = RandomForestRegressor(
        n_estimators=100, 
        max_depth=10, 
        random_state=42,
        min_samples_split=5,
        min_samples_leaf=2
    )
    rf_regressor.fit(X_train, y_train)
    joblib.dump(rf_regressor, "model\\housing_model.pkl")
    return rf_regressor

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model and print performance metrics.
    Args:
        model: Trained model
        X_test (numpy.ndarray): Test features.
        y_test (numpy.ndarray): Test target values.
    """
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Performance:")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    return {"mse": mse, "rmse": rmse, "r2": r2}

if __name__ == "__main__":
    print("Loading California Housing dataset...")
    X, y = load_data()
    print(f"Dataset shape: {X.shape[0]} samples, {X.shape[1]} features")
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print("Training Random Forest Regressor...")
    model = fit_model(X_train, y_train)
    
    print("Evaluating model...")
    evaluate_model(model, X_test, y_test)
    
    print("Model saved to ../model/housing_model.pkl")
