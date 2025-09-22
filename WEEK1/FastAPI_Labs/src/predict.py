import joblib
import numpy as np

def predict_house_price(X):
    """
    Predict house prices for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        y_pred (numpy.ndarray): Predicted house prices in hundreds of thousands of dollars.
    """
    model = joblib.load("../model/housing_model.pkl")
    y_pred = model.predict(X)
    return y_pred

def predict_with_confidence(X):
    """
    Predict house prices with confidence intervals using Random Forest.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        dict: Dictionary containing prediction, confidence interval, and individual tree predictions.
    """
    model = joblib.load("../model/housing_model.pkl")
    
    # Get predictions from all trees
    tree_predictions = np.array([tree.predict(X) for tree in model.estimators_])
    
    # Calculate statistics
    mean_pred = np.mean(tree_predictions, axis=0)
    std_pred = np.std(tree_predictions, axis=0)
    
    # 95% confidence interval (approximately)
    lower_bound = mean_pred - 1.96 * std_pred
    upper_bound = mean_pred + 1.96 * std_pred
    
    return {
        "prediction": mean_pred,
        "confidence_interval": {
            "lower": lower_bound,
            "upper": upper_bound
        },
        "std_deviation": std_pred
    }
