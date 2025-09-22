import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

def load_data():
    """
    Load the California Housing dataset and return the features and target values.
    Note: Using California Housing as Boston Housing is deprecated in newer sklearn versions.
    Returns:
        X (numpy.ndarray): The features of the housing dataset.
        y (numpy.ndarray): The target values (house prices in hundreds of thousands of dollars).
    """
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target
    return X, y

def get_feature_names():
    """
    Get the feature names for the California Housing dataset.
    Returns:
        feature_names (list): List of feature names.
    """
    housing = fetch_california_housing()
    return housing.feature_names

def split_data(X, y):
    """
    Split the data into training and testing sets.
    Args:
        X (numpy.ndarray): The features of the dataset.
        y (numpy.ndarray): The target values of the dataset.
    Returns:
        X_train, X_test, y_train, y_test (tuple): The split dataset.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=12)
    return X_train, X_test, y_train, y_test