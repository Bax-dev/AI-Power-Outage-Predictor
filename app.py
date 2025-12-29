"""
Flask Web Application for AI Power Outage Predictor
Provides web interface for predictions
"""

from flask import Flask, render_template, request, jsonify
from predict import OutagePredictor
from datetime import datetime
import os

app = Flask(__name__)

# Initialize predictor (will load model on first request)
predictor = None

def get_predictor():
    """Lazy load predictor to handle errors gracefully"""
    global predictor
    if predictor is None:
        try:
            predictor = OutagePredictor()
        except FileNotFoundError:
            return None
    return predictor

def get_live_weather(location):
    """Get live weather data for a location (fallback to defaults if API unavailable)"""
    # Default values for Nigerian climate
    default_temp = 28  # Average temperature in Nigeria
    default_humidity = 70  # Average humidity in Nigeria
    
    # Try to get live weather (optional - can be enhanced with actual API)
    # For now, return defaults with some variation based on time
    now = datetime.now()
    hour = now.hour
    
    # Simulate temperature variation (hotter during day)
    if 6 <= hour <= 18:
        temp = default_temp + (5 if hour >= 12 else 0)
    else:
        temp = default_temp - 3
    
    return {
        'temperature': temp,
        'humidity': default_humidity
    }

@app.route('/')
def homepage():
    """Render homepage"""
    pred = get_predictor()
    model_loaded = pred is not None
    
    # Get current time for default values (live data)
    now = datetime.now()
    current_hour = now.hour
    current_day = now.weekday()
    current_time_formatted = format_time(current_hour)
    
    return render_template('index.html', 
                         model_loaded=model_loaded,
                         current_hour=current_hour,
                         current_time_formatted=current_time_formatted,
                         current_day=current_day)

def format_time(hour):
    """Format hour as 1pm or 1am format"""
    if hour == 0:
        return "12am"
    elif hour < 12:
        return f"{hour}am"
    elif hour == 12:
        return "12pm"
    else:
        return f"{hour - 12}pm"

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    pred = get_predictor()
    
    if pred is None:
        return jsonify({
            'error': 'Model not found. Please train the model first by running train_model.py'
        }), 400
    
    try:
        # Get form data
        hour = int(request.form.get('hour', request.json.get('hour') if request.is_json else None))
        day_of_week = int(request.form.get('day_of_week', request.json.get('day_of_week') if request.is_json else None))
        location = request.form.get('location', request.json.get('location') if request.is_json else None)
        
        # Validate inputs
        if hour is None or not 0 <= hour <= 23:
            return jsonify({'error': 'Invalid hour. Must be between 0 and 23'}), 400
        
        if day_of_week is None or not 0 <= day_of_week <= 6:
            return jsonify({'error': 'Invalid day of week. Must be between 0 and 6'}), 400
        
        # Get live weather data for the location
        weather = get_live_weather(location)
        
        # Make prediction with live data
        result = pred.predict(
            hour, 
            day_of_week, 
            location,
            temperature=weather['temperature'],
            humidity=weather['humidity']
        )
        
        return jsonify(result)
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/predict-range', methods=['POST'])
def predict_range():
    """Handle prediction for time range"""
    pred = get_predictor()
    
    if pred is None:
        return jsonify({
            'error': 'Model not found. Please train the model first by running train_model.py'
        }), 400
    
    try:
        start_hour = int(request.json.get('start_hour'))
        end_hour = int(request.json.get('end_hour'))
        day_of_week = int(request.json.get('day_of_week'))
        location = request.json.get('location')
        
        # Validate
        if not 0 <= start_hour <= 23 or not 0 <= end_hour <= 23:
            return jsonify({'error': 'Invalid hour range'}), 400
        if start_hour > end_hour:
            return jsonify({'error': 'Start hour must be before end hour'}), 400
        if not 0 <= day_of_week <= 6:
            return jsonify({'error': 'Invalid day of week'}), 400
        
        results = pred.predict_for_time_range(start_hour, end_hour, day_of_week, location)
        
        return jsonify({'predictions': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/locations')
def get_locations():
    """Get available locations"""
    pred = get_predictor()
    if pred is None:
        return jsonify({'locations': []})
    
    return jsonify({'locations': pred.available_locations})

if __name__ == '__main__':
    # Check if model exists
    if not os.path.exists('power_outage_model.pkl'):
        print("WARNING: Model not found. Please train the model first:")
        print("  1. python data_generator.py")
        print("  2. python train_model.py")
        print("\nStarting server anyway...")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

