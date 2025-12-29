# AI Power Outage Predictor

A completely AI-powered system that predicts power outage probability using Random Forest machine learning. The system analyzes time patterns, day of week, location, and environmental factors to provide accurate outage predictions.

## Features

-  **Fully AI-Powered**: Uses Random Forest classifier for intelligent predictions
-  **Web Interface**: Beautiful, modern HTML homepage with interactive predictions
-  **Feature Engineering**: Advanced time-based features (cyclic encoding, peak hours, seasons)
- **Location-Aware**: Supports multiple locations with location-specific patterns
-  **Time-Based Analysis**: Considers hour of day, day of week, and seasonal patterns
-  **Probability Output**: Provides percentage probability of power outage
-  **Risk Assessment**: Categorizes risk levels (Low, Moderate, High, Very High)

## Technology Stack

- **Python 3.8+**
- **Flask**: Web framework for HTML interface
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Random Forest machine learning model
- **NumPy**: Numerical computations
- **Joblib**: Model persistence

## Installation

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Quick Start

### Step 1: Generate Historical Data

Generate synthetic historical power outage data for training:

```bash
python data_generator.py
```

This creates `historical_outage_data.csv` with 365 days of hourly data.

### Step 2: Train the AI Model

Train the Random Forest model on the historical data:

```bash
python train_model.py
```

This will:
- Engineer features from raw data
- Train a Random Forest classifier
- Evaluate model performance
- Save the trained model as `power_outage_model.pkl`

### Step 3: Make Predictions

#### Option A: Web Interface (Recommended)

Start the web server:

```bash
python app.py
```

Then open your browser and navigate to:
```
http://localhost:5000
```

You'll see a beautiful homepage where you can:
- Enter hour of day and day of week
- Select location (optional)
- Get instant AI-powered predictions
- View probability percentages and risk levels with visual indicators

#### Option B: Command Line Interface

Run the main application:

```bash
python main.py
```

Or for a quick prediction using current time:

```bash
python main.py --quick
```

## Usage Examples

### Interactive Mode

```bash
python main.py
```

Then follow the prompts to enter:
- Hour of day (0-23)
- Day of week (0=Monday, 6=Sunday)
- Location (optional)

### Programmatic Usage

```python
from predict import OutagePredictor

# Initialize predictor
predictor = OutagePredictor()

# Predict for specific time
result = predictor.predict(
    hour=18,           # 6 PM
    day_of_week=5,     # Saturday
    location='Downtown'
)

print(f"Outage Probability: {result['outage_probability_percent']:.2f}%")
print(f"Risk Level: {result['risk_level']}")
```

### Predict for Time Range

```python
# Predict for multiple hours
results = predictor.predict_for_time_range(
    start_hour=7,
    end_hour=21,
    day_of_week=0,  # Monday
    location='Industrial'
)

for result in results:
    print(f"Hour {result['hour']:02d}:00 - {result['outage_probability_percent']:.2f}%")
```

## Input Parameters

- **Hour**: Time of day (0-23)
- **Day of Week**: 0=Monday, 1=Tuesday, ..., 6=Sunday
- **Location** (optional): One of: Downtown, Suburbs, Industrial, Residential, Commercial
- **Temperature** (optional): Temperature in Celsius (default: 25°C)
- **Humidity** (optional): Humidity percentage (default: 60%)

## Output

The system provides:
- **Outage Probability**: Percentage (0-100%)
- **Predicted Outage**: Boolean (Yes/No)
- **Risk Level**: Categorical (Low, Moderate, High, Very High)
- **Visual Risk Indicator**: Bar chart representation

## How It Works

### AI Model Architecture

1. **Feature Engineering**:
   - Cyclic encoding of time features (sin/cos transformations)
   - Peak hour detection (morning 7-9, evening 6-9)
   - Weekend/weekday indicators
   - Seasonal patterns (summer/winter)
   - Location one-hot encoding
   - Normalized weather features

2. **Random Forest Model**:
   - 200 decision trees
   - Balanced class weights for imbalanced data
   - Feature importance analysis
   - Probability calibration

3. **Prediction Pipeline**:
   - Feature extraction from input parameters
   - Model inference
   - Probability calculation
   - Risk categorization

## Model Performance

The model typically achieves:
- **Accuracy**: 85-90%+
- **Feature Importance**: Time-based features (hour, peak hours) are most predictive
- **Handles**: Imbalanced data with class weighting

## File Structure

```
.
├── app.py                     # Flask web application
├── data_generator.py          # Generate synthetic historical data
├── train_model.py             # Train Random Forest model
├── predict.py                 # Prediction module
├── main.py                    # CLI application interface
├── example_usage.py           # Example usage demonstrations
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── templates/                 # HTML templates
│   ├── base.html             # Base template
│   └── index.html            # Homepage
├── static/                    # Static files
│   ├── style.css             # Modern CSS styling
│   └── script.js             # JavaScript for interactivity
├── historical_outage_data.csv # Generated training data (after step 1)
└── power_outage_model.pkl     # Trained model (after step 2)
```

## Customization

### Add More Locations

Edit `data_generator.py` to add locations:

```python
locations = ['Downtown', 'Suburbs', 'Industrial', 'Residential', 'Commercial', 'NewArea']
```

### Adjust Model Parameters

Edit `train_model.py` to modify Random Forest parameters:

```python
self.model = RandomForestClassifier(
    n_estimators=300,      # More trees
    max_depth=20,          # Deeper trees
    min_samples_split=5,   # Different split criteria
    ...
)
```

### Modify Data Patterns

Edit `data_generator.py` to change outage probability patterns based on your requirements.

## License

This project is provided as-is for educational and demonstration purposes.

## Contributing

Feel free to enhance the model with:
- Real historical data integration
- Additional features (weather API, grid load data)
- API endpoints for external integrations
- Real-time monitoring dashboard
- User authentication and history tracking

## Support

For issues or questions, please check:
1. Ensure all dependencies are installed
2. Run data generation before training
3. Train model before making predictions
4. Check file paths and permissions

---

