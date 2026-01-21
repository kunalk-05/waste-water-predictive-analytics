"""
FILE 2: ADD ROLLING WINDOW FEATURES
Run this after File 1
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("ADDING ROLLING WINDOW FEATURES")
print("="*80)

# Load dataset
df = pd.read_csv('pump_failure_dataset.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"\nLoaded {len(df):,} records")
print(f"Pumps: {df['pump_id'].nunique()}")

# Sort
df = df.sort_values(['pump_id', 'timestamp']).reset_index(drop=True)

print("\nCalculating rolling features...")
print("  This may take 2-3 minutes...")

def calculate_rolling_features(group):
    """Calculate all rolling window features"""
    
    group = group.sort_values('timestamp').copy()
    
    # 1-HOUR WINDOWS (12 intervals × 5min)
    group['mean_efficiency_1h'] = group['wire_to_water_efficiency_pct'].rolling(
        window=12, min_periods=1).mean()
    group['max_vibration_1h'] = group['vibration_mm_s'].rolling(
        window=12, min_periods=1).max()
    group['mean_temp_1h'] = group['bearing_temperature_f'].rolling(
        window=12, min_periods=1).mean()
    
    # 24-HOUR WINDOWS (288 intervals)
    group['mean_efficiency_24h'] = group['wire_to_water_efficiency_pct'].rolling(
        window=288, min_periods=1).mean()
    group['max_vibration_24h'] = group['vibration_mm_s'].rolling(
        window=288, min_periods=1).max()
    group['vibration_std_24h'] = group['vibration_mm_s'].rolling(
        window=288, min_periods=1).std()
    group['mean_temp_24h'] = group['bearing_temperature_f'].rolling(
        window=288, min_periods=1).mean()
    group['temp_std_24h'] = group['bearing_temperature_f'].rolling(
        window=288, min_periods=1).std()
    
    # TREND SLOPES (24-hour)
    def calc_slope(series):
        if len(series) < 2:
            return 0
        x = np.arange(len(series))
        if series.std() == 0:
            return 0
        try:
            slope = np.polyfit(x, series, 1)[0]
            return slope
        except:
            return 0
    
    group['efficiency_slope_24h'] = group['wire_to_water_efficiency_pct'].rolling(
        window=288, min_periods=24).apply(calc_slope, raw=False)
    group['vibration_slope_24h'] = group['vibration_mm_s'].rolling(
        window=288, min_periods=24).apply(calc_slope, raw=False)
    group['temp_slope_24h'] = group['bearing_temperature_f'].rolling(
        window=288, min_periods=24).apply(calc_slope, raw=False)
    
    # DELTA FEATURES
    group['efficiency_delta'] = group['wire_to_water_efficiency_pct'] - group['mean_efficiency_24h']
    group['vibration_delta'] = group['vibration_mm_s'] - group['max_vibration_1h']
    group['temp_delta'] = group['bearing_temperature_f'] - group['mean_temp_24h']
    
    return group

# Apply to each pump
df = df.groupby('pump_id', group_keys=False).apply(calculate_rolling_features)

# Fill NaN
df = df.fillna(method='bfill').fillna(0)

print("✓ Rolling features calculated!")

# Verify
print("\n" + "="*80)
print("NEW FEATURES ADDED")
print("="*80)
new_features = [
    'mean_efficiency_1h', 'max_vibration_1h', 'mean_temp_1h',
    'mean_efficiency_24h', 'max_vibration_24h', 'vibration_std_24h',
    'mean_temp_24h', 'temp_std_24h',
    'efficiency_slope_24h', 'vibration_slope_24h', 'temp_slope_24h',
    'efficiency_delta', 'vibration_delta', 'temp_delta'
]

for i, feat in enumerate(new_features, 1):
    print(f"  {i:2d}. {feat}")

# Sample statistics
print("\n" + "="*80)
print("SAMPLE STATISTICS")
print("="*80)
print(f"\nEfficiency Slope (24h):")
print(f"  Mean: {df['efficiency_slope_24h'].mean():.6f}")
print(f"  Std:  {df['efficiency_slope_24h'].std():.6f}")

print(f"\nVibration Slope (24h):")
print(f"  Mean: {df['vibration_slope_24h'].mean():.6f}")
print(f"  Std:  {df['vibration_slope_24h'].std():.6f}")

# Save
output_file = 'pump_failure_dataset_with_features.csv'
df.to_csv(output_file, index=False)

print("\n" + "="*80)
print(f"✓ SUCCESS! Enhanced dataset saved to: {output_file}")
print(f"✓ Records: {len(df):,}")
print(f"✓ Total columns: {len(df.columns)}")
print(f"✓ New features: {len(new_features)}")
print("\nNEXT STEP: Run file 3 to train the model")
print("="*80)

