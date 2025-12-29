"""
Example usage of the AI Power Outage Predictor
Demonstrates programmatic usage of the prediction system
"""

from predict import OutagePredictor
from datetime import datetime

def example_basic_prediction():
    """Example: Basic prediction for a specific time"""
    print("=" * 70)
    print("Example 1: Basic Prediction")
    print("=" * 70)
    
    predictor = OutagePredictor()
    
    # Predict for 6 PM on Saturday
    result = predictor.predict(
        hour=18,
        day_of_week=5,  # Saturday
        location='Downtown'
    )
    
    print(f"\nTime: {result['hour']:02d}:00 on {result['day_name']}")
    print(f"Location: {result['location']}")
    print(f"Outage Probability: {result['outage_probability_percent']:.2f}%")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Predicted Outage: {'YES' if result['predicted_outage'] else 'NO'}")
    print()

def example_time_range():
    """Example: Predict for a range of hours"""
    print("=" * 70)
    print("Example 2: Prediction for Time Range")
    print("=" * 70)
    
    predictor = OutagePredictor()
    
    # Predict for Monday, 7 AM to 9 PM
    results = predictor.predict_for_time_range(
        start_hour=7,
        end_hour=21,
        day_of_week=0,  # Monday
        location='Industrial'
    )
    
    print(f"\nPredictions for Monday (Industrial Area):")
    print("-" * 70)
    print(f"{'Hour':<8} {'Probability':<15} {'Risk Level':<15} {'Outage':<10}")
    print("-" * 70)
    
    for result in results:
        print(f"{result['hour']:02d}:00    "
              f"{result['outage_probability_percent']:>6.2f}%       "
              f"{result['risk_level']:<15} "
              f"{'YES' if result['predicted_outage'] else 'NO':<10}")
    print()

def example_peak_hours():
    """Example: Compare peak vs off-peak hours"""
    print("=" * 70)
    print("Example 3: Peak Hours vs Off-Peak Hours")
    print("=" * 70)
    
    predictor = OutagePredictor()
    
    # Peak morning hour
    peak_morning = predictor.predict(8, 1, 'Commercial')  # 8 AM, Tuesday
    
    # Peak evening hour
    peak_evening = predictor.predict(19, 1, 'Commercial')  # 7 PM, Tuesday
    
    # Off-peak hour
    off_peak = predictor.predict(3, 1, 'Commercial')  # 3 AM, Tuesday
    
    print(f"\nComparison for Tuesday (Commercial Area):")
    print("-" * 70)
    print(f"{'Time':<10} {'Probability':<15} {'Risk Level':<15}")
    print("-" * 70)
    print(f"08:00 (Peak)  {peak_morning['outage_probability_percent']:>6.2f}%       {peak_morning['risk_level']:<15}")
    print(f"19:00 (Peak)  {peak_evening['outage_probability_percent']:>6.2f}%       {peak_evening['risk_level']:<15}")
    print(f"03:00 (Off)   {off_peak['outage_probability_percent']:>6.2f}%       {off_peak['risk_level']:<15}")
    print()

def example_weekend_vs_weekday():
    """Example: Compare weekend vs weekday"""
    print("=" * 70)
    print("Example 4: Weekend vs Weekday Comparison")
    print("=" * 70)
    
    predictor = OutagePredictor()
    
    # Same hour, different days
    weekday = predictor.predict(18, 1, 'Residential')  # 6 PM, Tuesday
    weekend = predictor.predict(18, 6, 'Residential')   # 6 PM, Sunday
    
    print(f"\nComparison for 6 PM (Residential Area):")
    print("-" * 70)
    print(f"{'Day':<12} {'Probability':<15} {'Risk Level':<15}")
    print("-" * 70)
    print(f"Weekday       {weekday['outage_probability_percent']:>6.2f}%       {weekday['risk_level']:<15}")
    print(f"Weekend       {weekend['outage_probability_percent']:>6.2f}%       {weekend['risk_level']:<15}")
    print()

def example_all_locations():
    """Example: Compare all locations"""
    print("=" * 70)
    print("Example 5: Location Comparison")
    print("=" * 70)
    
    predictor = OutagePredictor()
    
    locations = ['Downtown', 'Suburbs', 'Industrial', 'Residential', 'Commercial']
    
    print(f"\nPredictions for 6 PM on Friday:")
    print("-" * 70)
    print(f"{'Location':<15} {'Probability':<15} {'Risk Level':<15}")
    print("-" * 70)
    
    for location in locations:
        result = predictor.predict(18, 4, location)  # 6 PM, Friday
        print(f"{location:<15} {result['outage_probability_percent']:>6.2f}%       {result['risk_level']:<15}")
    print()

if __name__ == '__main__':
    try:
        print("\nAI Power Outage Predictor - Usage Examples\n")
        
        example_basic_prediction()
        example_time_range()
        example_peak_hours()
        example_weekend_vs_weekday()
        example_all_locations()
        
        print("=" * 70)
        print("All examples completed successfully!")
        print("=" * 70)
        
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nPlease ensure you have:")
        print("1. Generated data: python data_generator.py")
        print("2. Trained model: python train_model.py")
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()

