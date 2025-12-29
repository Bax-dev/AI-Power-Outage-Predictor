"""
AI Power Outage Predictor - Main Application
Completely AI-powered prediction system using Random Forest
"""

import sys
from datetime import datetime
from predict import OutagePredictor

def print_header():
    """Print application header"""
    print("=" * 70)
    print(" " * 15 + "AI POWER OUTAGE PREDICTOR")
    print(" " * 10 + "Powered by Random Forest Machine Learning")
    print("=" * 70)
    print()

def print_prediction(result):
    """Format and print prediction results"""
    print("\n" + "-" * 70)
    print("PREDICTION RESULTS")
    print("-" * 70)
    print(f"Time: {result['hour']:02d}:00 ({result['day_name']})")
    print(f"Location: {result['location']}")
    print(f"\nOutage Probability: {result['outage_probability_percent']:.2f}%")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Predicted Outage: {'YES' if result['predicted_outage'] else 'NO'}")
    print("-" * 70)
    
    # Visual indicator
    prob = result['outage_probability']
    bar_length = int(prob * 50)
    bar = "█" * bar_length + "░" * (50 - bar_length)
    print(f"\nRisk Visualization: [{bar}]")
    print()

def get_user_input():
    """Get prediction parameters from user"""
    print("Enter prediction parameters:")
    print()
    
    # Hour
    while True:
        try:
            hour = int(input("Hour of day (0-23): "))
            if 0 <= hour <= 23:
                break
            else:
                print("Please enter a value between 0 and 23")
        except ValueError:
            print("Please enter a valid number")
    
    # Day of week
    print("\nDay of week:")
    print("0 = Monday, 1 = Tuesday, 2 = Wednesday, 3 = Thursday")
    print("4 = Friday, 5 = Saturday, 6 = Sunday")
    while True:
        try:
            day_of_week = int(input("Day of week (0-6): "))
            if 0 <= day_of_week <= 6:
                break
            else:
                print("Please enter a value between 0 and 6")
        except ValueError:
            print("Please enter a valid number")
    
    # Location (optional)
    print("\nLocation (optional, press Enter to skip):")
    location = input("Location: ").strip()
    if not location:
        location = None
    
    return hour, day_of_week, location

def interactive_mode():
    """Run interactive prediction mode"""
    try:
        predictor = OutagePredictor()
        print("Model loaded successfully!")
        print()
        
        while True:
            hour, day_of_week, location = get_user_input()
            
            print("\nProcessing with AI model...")
            result = predictor.predict(hour, day_of_week, location)
            print_prediction(result)
            
            print("Make another prediction? (y/n): ", end="")
            if input().lower() != 'y':
                break
            print()
    
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nPlease train the model first by running:")
        print("  1. python data_generator.py")
        print("  2. python train_model.py")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)

def quick_predict_mode():
    """Quick prediction using current time"""
    try:
        predictor = OutagePredictor()
        now = datetime.now()
        hour = now.hour
        day_of_week = now.weekday()
        
        print(f"Predicting for current time: {hour:02d}:00 ({now.strftime('%A')})")
        print("Processing with AI model...\n")
        
        result = predictor.predict(hour, day_of_week)
        print_prediction(result)
    
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nPlease train the model first by running:")
        print("  1. python data_generator.py")
        print("  2. python train_model.py")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)

def main():
    """Main application entry point"""
    print_header()
    
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        quick_predict_mode()
    else:
        print("Choose mode:")
        print("1. Interactive mode (enter custom parameters)")
        print("2. Quick prediction (use current time)")
        print()
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == '2':
            quick_predict_mode()
        else:
            interactive_mode()
    
    print("\nThank you for using AI Power Outage Predictor!")
    print("=" * 70)

if __name__ == '__main__':
    main()

