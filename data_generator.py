"""
Data Generator for AI Power Outage Predictor
Generates synthetic historical data for training the AI model
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_historical_data(num_days=365, locations=None):
    """
    Generate synthetic historical power outage data
    
    Args:
        num_days: Number of days of historical data to generate
        locations: List of location names (optional)
    
    Returns:
        DataFrame with historical power outage data
    """
    if locations is None:
        # Nigerian states
        locations = [
            'Lagos', 'Kano', 'Abuja', 'Rivers', 'Kaduna', 'Oyo', 'Delta', 'Ogun',
            'Enugu', 'Katsina', 'Anambra', 'Bauchi', 'Benue', 'Borno', 'Cross River',
            'Edo', 'Imo', 'Jigawa', 'Kwara', 'Niger', 'Plateau', 'Sokoto', 'Akwa Ibom',
            'Adamawa', 'Ebonyi', 'Ekiti', 'Gombe', 'Kebbi', 'Nasarawa', 'Osun', 'Taraba',
            'Yobe', 'Zamfara', 'Bayelsa', 'Abia'
        ]
    
    data = []
    start_date = datetime.now() - timedelta(days=num_days)
    
    # Define patterns for power outages
    # Higher probability during peak hours (morning 7-9, evening 6-9)
    # Higher probability on weekends
    # Higher probability during summer months (June-August)
    # Some locations have higher outage rates
    
    for day in range(num_days):
        current_date = start_date + timedelta(days=day)
        day_of_week = current_date.weekday()  # 0=Monday, 6=Sunday
        month = current_date.month
        is_weekend = day_of_week >= 5
        
        for location in locations:
            # Generate hourly data
            for hour in range(24):
                # Base probability factors
                peak_hour_factor = 1.0
                if hour in [7, 8, 9, 18, 19, 20, 21]:  # Peak hours
                    peak_hour_factor = 2.5
                elif hour in [22, 23, 0, 1, 2, 3, 4, 5, 6]:  # Off-peak hours
                    peak_hour_factor = 0.3
                
                weekend_factor = 1.5 if is_weekend else 1.0
                summer_factor = 1.8 if month in [6, 7, 8] else 1.0
                
                # Location-specific factors for Nigerian states
                # Major cities and industrial areas have higher outage rates
                high_outage_states = ['Lagos', 'Kano', 'Abuja', 'Rivers', 'Kaduna', 'Delta', 'Ogun']
                medium_outage_states = ['Oyo', 'Enugu', 'Katsina', 'Anambra', 'Edo', 'Imo', 'Cross River', 'Akwa Ibom']
                
                if location in high_outage_states:
                    location_factor = 1.4
                elif location in medium_outage_states:
                    location_factor = 1.1
                else:
                    location_factor = 0.9
                
                # Calculate outage probability
                base_prob = 0.05  # 5% base probability
                outage_prob = base_prob * peak_hour_factor * weekend_factor * summer_factor * location_factor
                outage_prob = min(outage_prob, 0.95)  # Cap at 95%
                
                # Simulate outage occurrence
                outage_occurred = np.random.random() < outage_prob
                
                # Add some randomness and noise
                if outage_occurred:
                    # Outage duration in minutes (5-180 minutes)
                    duration = np.random.randint(5, 180)
                else:
                    duration = 0
                
                data.append({
                    'timestamp': current_date.replace(hour=hour, minute=0, second=0, microsecond=0),
                    'hour': hour,
                    'day_of_week': day_of_week,
                    'month': month,
                    'location': location,
                    'outage_occurred': 1 if outage_occurred else 0,
                    'outage_duration_minutes': duration,
                    'temperature': np.random.normal(25, 10),  # Simulated temperature
                    'humidity': np.random.normal(60, 20),  # Simulated humidity
                })
    
    df = pd.DataFrame(data)
    return df

def save_data(df, filename='historical_outage_data.csv'):
    """Save generated data to CSV"""
    df.to_csv(filename, index=False)
    print(f"Data saved to {filename}")
    print(f"Total records: {len(df)}")
    print(f"Outage occurrences: {df['outage_occurred'].sum()}")
    print(f"Outage rate: {df['outage_occurred'].mean() * 100:.2f}%")

if __name__ == '__main__':
    print("Generating historical power outage data for Nigerian states...")
    nigerian_states = [
        'Lagos', 'Kano', 'Abuja', 'Rivers', 'Kaduna', 'Oyo', 'Delta', 'Ogun',
        'Enugu', 'Katsina', 'Anambra', 'Bauchi', 'Benue', 'Borno', 'Cross River',
        'Edo', 'Imo', 'Jigawa', 'Kwara', 'Niger', 'Plateau', 'Sokoto', 'Akwa Ibom',
        'Adamawa', 'Ebonyi', 'Ekiti', 'Gombe', 'Kebbi', 'Nasarawa', 'Osun', 'Taraba',
        'Yobe', 'Zamfara', 'Bayelsa', 'Abia'
    ]
    df = generate_historical_data(num_days=365, locations=nigerian_states)
    save_data(df, 'historical_outage_data.csv')
    print("\nFirst few records:")
    print(df.head(10))

