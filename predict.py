"""
AI Prediction Module
Uses trained Random Forest model to predict power outage probability
"""

import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import os

class OutagePredictor:
    """AI-powered prediction interface for power outages"""
    
    def __init__(self, model_path='power_outage_model.pkl'):
        """Initialize predictor with trained model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file {model_path} not found. "
                "Please train the model first by running train_model.py"
            )
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.feature_columns = model_data['feature_columns']
        
        # Store location options from training
        self.available_locations = [
            col.replace('location_', '') 
            for col in self.feature_columns 
            if col.startswith('location_')
        ]
    
    def predict(self, hour, day_of_week, location=None, temperature=25, humidity=60):
        """
        Predict power outage probability
        
        Args:
            hour: Hour of day (0-23)
            day_of_week: Day of week (0=Monday, 6=Sunday)
            location: Location name (optional, defaults to first available)
            temperature: Temperature in Celsius (optional)
            humidity: Humidity percentage (optional)
        
        Returns:
            Dictionary with prediction results
        """
        # Validate inputs
        if not 0 <= hour <= 23:
            raise ValueError("Hour must be between 0 and 23")
        if not 0 <= day_of_week <= 6:
            raise ValueError("Day of week must be between 0 (Monday) and 6 (Sunday)")
        
        # Use first available location if not specified
        if location is None:
            location = self.available_locations[0] if self.available_locations else 'Lagos'
        
        # Create feature vector
        features = self._create_features(hour, day_of_week, location, temperature, humidity)
        
        # Predict
        probability = self.model.predict_proba(features)[0, 1]
        prediction = self.model.predict(features)[0]
        
        return {
            'outage_probability': float(probability),
            'outage_probability_percent': float(probability * 100),
            'predicted_outage': bool(prediction),
            'hour': hour,
            'time_formatted': self._format_time(hour),
            'day_of_week': day_of_week,
            'day_name': self._get_day_name(day_of_week),
            'location': location,
            'risk_level': self._get_risk_level(probability)
        }
    
    def _create_features(self, hour, day_of_week, location, temperature, humidity):
        """Create feature vector matching training data format"""
        # Time-based cyclic features
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        day_sin = np.sin(2 * np.pi * day_of_week / 7)
        day_cos = np.cos(2 * np.pi * day_of_week / 7)
        
        # Get current month for seasonal features
        current_month = datetime.now().month
        month_sin = np.sin(2 * np.pi * current_month / 12)
        month_cos = np.cos(2 * np.pi * current_month / 12)
        
        # Peak hour indicators
        is_peak_morning = 1 if 7 <= hour <= 9 else 0
        is_peak_evening = 1 if 18 <= hour <= 21 else 0
        is_off_peak = 1 if hour >= 22 or hour <= 6 else 0
        
        # Weekend indicator
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Season indicators
        is_summer = 1 if current_month in [6, 7, 8] else 0
        is_winter = 1 if current_month in [12, 1, 2] else 0
        
        # Normalize temperature and humidity (using approximate means/stds)
        # In production, these should match training data statistics
        temp_mean, temp_std = 25, 10
        hum_mean, hum_std = 60, 20
        temperature_normalized = (temperature - temp_mean) / temp_std
        humidity_normalized = (humidity - hum_mean) / hum_std
        
        # Build feature dictionary
        features_dict = {
            'hour_sin': hour_sin,
            'hour_cos': hour_cos,
            'day_sin': day_sin,
            'day_cos': day_cos,
            'month_sin': month_sin,
            'month_cos': month_cos,
            'is_peak_morning': is_peak_morning,
            'is_peak_evening': is_peak_evening,
            'is_off_peak': is_off_peak,
            'is_weekend': is_weekend,
            'is_summer': is_summer,
            'is_winter': is_winter,
            'temperature_normalized': temperature_normalized,
            'humidity_normalized': humidity_normalized
        }
        
        # Add location one-hot encoding
        for loc in self.available_locations:
            features_dict[f'location_{loc}'] = 1 if location == loc else 0
        
        # Create DataFrame with same column order as training
        feature_df = pd.DataFrame([features_dict])
        
        # Ensure all required columns exist
        for col in self.feature_columns:
            if col not in feature_df.columns:
                feature_df[col] = 0
        
        # Reorder columns to match training
        feature_df = feature_df[self.feature_columns]
        
        return feature_df
    
    def _get_day_name(self, day_of_week):
        """Convert day of week number to name"""
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        return days[day_of_week]
    
    def _format_time(self, hour):
        """Format hour as 1pm or 1am format"""
        if hour == 0:
            return "12am"
        elif hour < 12:
            return f"{hour}am"
        elif hour == 12:
            return "12pm"
        else:
            return f"{hour - 12}pm"
    
    def _get_risk_level(self, probability):
        """Categorize risk level based on probability"""
        if probability < 0.2:
            return "Low"
        elif probability < 0.4:
            return "Moderate"
        elif probability < 0.6:
            return "High"
        else:
            return "Very High"
    
    def predict_for_time_range(self, start_hour, end_hour, day_of_week, location=None):
        """Predict outage probability for a range of hours"""
        results = []
        for hour in range(start_hour, end_hour + 1):
            if hour > 23:
                break
            result = self.predict(hour, day_of_week, location)
            results.append(result)
        return results

