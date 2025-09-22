from fastapi import FastAPI, status, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from predict import predict_house_price, predict_with_confidence
import numpy as np


app = FastAPI(
    title="California Housing Price Prediction API",
    description="Predict house prices using Random Forest Regressor based on California Housing dataset",
    version="1.0.0"
)

class HousingData(BaseModel):
    """
    California Housing features:
    - MedInc: median income in block group
    - HouseAge: median house age in block group  
    - AveRooms: average number of rooms per household
    - AveBedrms: average number of bedrooms per household
    - Population: block group population
    - AveOccup: average number of household members
    - Latitude: house block group latitude
    - Longitude: house block group longitude
    """
    MedInc: float  # Median income in block group
    HouseAge: float  # Median house age in block group
    AveRooms: float  # Average number of rooms per household
    AveBedrms: float  # Average number of bedrooms per household
    Population: float  # Block group population
    AveOccup: float  # Average number of household members
    Latitude: float  # House block group latitude
    Longitude: float  # House block group longitude

class HousingResponse(BaseModel):
    predicted_price: float
    price_in_dollars: float  # Convert to actual dollars
    
class HousingResponseWithConfidence(BaseModel):
    predicted_price: float
    price_in_dollars: float
    confidence_interval: dict
    std_deviation: float

class BatchHousingData(BaseModel):
    houses: List[HousingData]

class BatchHousingResponse(BaseModel):
    predictions: List[HousingResponse]

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    return {
        "status": "healthy",
        "model": "Random Forest Regressor",
        "dataset": "California Housing",
        "description": "House price prediction API"
    }

@app.get("/model-info")
async def get_model_info():
    """Get information about the model and features."""
    return {
        "model_type": "Random Forest Regressor",
        "algorithm": "scikit-learn RandomForestRegressor",
        "dataset": "California Housing Dataset",
        "features": [
            "MedInc: Median income in block group",
            "HouseAge: Median house age in block group",
            "AveRooms: Average number of rooms per household", 
            "AveBedrms: Average number of bedrooms per household",
            "Population: Block group population",
            "AveOccup: Average number of household members",
            "Latitude: House block group latitude",
            "Longitude: House block group longitude"
        ],
        "target": "House value in hundreds of thousands of dollars"
    }

@app.post("/predict", response_model=HousingResponse)
async def predict_house_price_endpoint(housing_features: HousingData):
    """Predict house price based on housing features."""
    try:
        features = [[
            housing_features.MedInc,
            housing_features.HouseAge,
            housing_features.AveRooms,
            housing_features.AveBedrms,
            housing_features.Population,
            housing_features.AveOccup,
            housing_features.Latitude,
            housing_features.Longitude
        ]]

        prediction = predict_house_price(features)
        predicted_value = float(prediction[0])
        price_in_dollars = predicted_value * 100000  # Convert to actual dollars
        
        return HousingResponse(
            predicted_price=predicted_value,
            price_in_dollars=price_in_dollars
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-with-confidence", response_model=HousingResponseWithConfidence)
async def predict_with_confidence_endpoint(housing_features: HousingData):
    """Predict house price with confidence intervals."""
    try:
        features = [[
            housing_features.MedInc,
            housing_features.HouseAge,
            housing_features.AveRooms,
            housing_features.AveBedrms,
            housing_features.Population,
            housing_features.AveOccup,
            housing_features.Latitude,
            housing_features.Longitude
        ]]

        result = predict_with_confidence(features)
        predicted_value = float(result["prediction"][0])
        price_in_dollars = predicted_value * 100000
        
        # Convert confidence interval to dollars
        confidence_interval = {
            "lower": float(result["confidence_interval"]["lower"][0]) * 100000,
            "upper": float(result["confidence_interval"]["upper"][0]) * 100000
        }
        
        return HousingResponseWithConfidence(
            predicted_price=predicted_value,
            price_in_dollars=price_in_dollars,
            confidence_interval=confidence_interval,
            std_deviation=float(result["std_deviation"][0])
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-batch", response_model=BatchHousingResponse)
async def predict_batch_houses(batch_data: BatchHousingData):
    """Predict prices for multiple houses at once."""
    try:
        features_list = []
        for house in batch_data.houses:
            features_list.append([
                house.MedInc, house.HouseAge, house.AveRooms, house.AveBedrms,
                house.Population, house.AveOccup, house.Latitude, house.Longitude
            ])
        
        features_array = np.array(features_list)
        predictions = predict_house_price(features_array)
        
        responses = []
        for pred in predictions:
            predicted_value = float(pred)
            price_in_dollars = predicted_value * 100000
            responses.append(HousingResponse(
                predicted_price=predicted_value,
                price_in_dollars=price_in_dollars
            ))
        
        return BatchHousingResponse(predictions=responses)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
