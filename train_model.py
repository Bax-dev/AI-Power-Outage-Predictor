"""
AI Model Training Script
Trains a Random Forest model to predict power outage probability
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

class PowerOutagePredictor:
    """AI-powered Power Outage Predictor using Random Forest"""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        
    def load_data(self, filename='historical_outage_data.csv'):
        """Load historical data"""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Data file {filename} not found. Please run data_generator.py first.")
        
        df = pd.read_csv(filename)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    
    def engineer_features(self, df):
        """Create AI features from raw data"""
        df = df.copy()
        
        # Time-based features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Peak hour indicators
        df['is_peak_morning'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
        df['is_peak_evening'] = ((df['hour'] >= 18) & (df['hour'] <= 21)).astype(int)
        df['is_off_peak'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        
        # Weekend indicator
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Season indicators
        df['is_summer'] = (df['month'].isin([6, 7, 8])).astype(int)
        df['is_winter'] = (df['month'].isin([12, 1, 2])).astype(int)
        
        # Location encoding (one-hot)
        location_dummies = pd.get_dummies(df['location'], prefix='location')
        df = pd.concat([df, location_dummies], axis=1)
        
        # Weather features (normalized)
        df['temperature_normalized'] = (df['temperature'] - df['temperature'].mean()) / df['temperature'].std()
        df['humidity_normalized'] = (df['humidity'] - df['humidity'].mean()) / df['humidity'].std()
        
        return df
    
    def prepare_features(self, df):
        """Select and prepare features for model training"""
        # Base features
        feature_cols = [
            'hour_sin', 'hour_cos',
            'day_sin', 'day_cos',
            'month_sin', 'month_cos',
            'is_peak_morning', 'is_peak_evening', 'is_off_peak',
            'is_weekend', 'is_summer', 'is_winter',
            'temperature_normalized', 'humidity_normalized'
        ]
        
        # Add location columns
        location_cols = [col for col in df.columns if col.startswith('location_')]
        feature_cols.extend(location_cols)
        
        # Ensure all columns exist
        available_cols = [col for col in feature_cols if col in df.columns]
        self.feature_columns = available_cols
        
        return df[available_cols]
    
    def train(self, df, test_size=0.2, n_estimators=100, random_state=42):
        """Train the Random Forest model"""
        print("Engineering features...")
        df = self.engineer_features(df)
        
        print("Preparing features...")
        X = self.prepare_features(df)
        y = df['outage_occurred']
        
        print(f"Features: {len(self.feature_columns)}")
        print(f"Training samples: {len(X)}")
        print(f"Outage rate: {y.mean() * 100:.2f}%")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print("\nTraining Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'  # Handle imbalanced data
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        print("\nEvaluating model...")
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nFeature Importance (Top 10):")
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        print(feature_importance.head(10).to_string(index=False))
        
        return self.model
    
    def save_model(self, filename='power_outage_model.pkl'):
        """Save trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        model_data = {
            'model': self.model,
            'feature_columns': self.feature_columns
        }
        joblib.dump(model_data, filename)
        print(f"\nModel saved to {filename}")
    
    def load_model(self, filename='power_outage_model.pkl'):
        """Load trained model"""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Model file {filename} not found. Please train the model first.")
        
        model_data = joblib.load(filename)
        self.model = model_data['model']
        self.feature_columns = model_data['feature_columns']
        print(f"Model loaded from {filename}")

if __name__ == '__main__':
    print("=" * 60)
    print("AI Power Outage Predictor - Model Training")
    print("=" * 60)
    
    predictor = PowerOutagePredictor()
    
    # Load data
    print("\nLoading historical data...")
    df = predictor.load_data('historical_outage_data.csv')
    
    # Train model
    predictor.train(df, n_estimators=200)
    
    # Save model
    predictor.save_model('power_outage_model.pkl')
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

