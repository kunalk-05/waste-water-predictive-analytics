"""
FILE 4: GENERATE PREDICTIONS AND ALERTS (FAST VERSION)
Compatible with optimized model
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("GENERATING PREDICTIONS AND ALERTS")
print("="*80)

# Load data
print("\nLoading data...")
df = pd.read_csv('pump_failure_dataset_with_features.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"Loaded {len(df):,} records")

# Load models
print("\nLoading models...")
with open('ensemble_model.pkl', 'rb') as f:
    model_package = pickle.load(f)

gb_model = model_package['gb_model']
rf_model = model_package['rf_model']
weights = model_package['weights']

print("✓ Loaded ensemble models")

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("✓ Loaded scaler")

with open('optimal_threshold.txt', 'r') as f:
    optimal_threshold = float(f.read())
print(f"✓ Loaded threshold: {optimal_threshold:.4f}")

# Features
FEATURE_COLUMNS = [
    'wire_to_water_efficiency_pct',
    'specific_energy_kwh_per_mg',
    'power_per_gpm',
    'load_factor',
    'vibration_mm_s',
    'bearing_temperature_f',
    'mean_efficiency_1h',
    'max_vibration_1h',
    'mean_temp_1h',
    'mean_efficiency_24h',
    'max_vibration_24h',
    'vibration_std_24h',
    'mean_temp_24h',
    'temp_std_24h',
    'efficiency_slope_24h',
    'vibration_slope_24h',
    'temp_slope_24h',
    'efficiency_delta',
    'vibration_delta',
    'temp_delta'
]

# Prepare features
print("\nPreparing features...")
X = df[FEATURE_COLUMNS]
X_scaled = scaler.transform(X)

# Predict
print("Generating predictions (this may take 2-3 minutes for 1.5M records)...")

# Ensemble prediction
gb_proba = gb_model.predict_proba(X_scaled)[:, 1]
rf_proba = rf_model.predict_proba(X_scaled)[:, 1]
df['risk_score'] = weights['gb'] * gb_proba + weights['rf'] * rf_proba

df['predicted_failure'] = (df['risk_score'] >= optimal_threshold).astype(int)

print("✓ Predictions complete")

# Assign risk states
def assign_risk_state(risk_score):
    if risk_score < 0.30:
        return 'NORMAL'
    elif risk_score < 0.55:
        return 'WATCH'
    elif risk_score < 0.75:
        return 'WARNING'
    else:
        return 'CRITICAL'

print("\nAssigning risk states...")
df['risk_state'] = df['risk_score'].apply(assign_risk_state)
print("✓ Risk states assigned")

# State persistence
print("\nApplying state persistence...")

def apply_state_persistence(group, min_consecutive=3):
    """Require N consecutive intervals before state transition"""
    group = group.sort_values('timestamp').copy()
    
    states = []
    durations = []
    current_state = 'NORMAL'
    count = 0
    
    for state in group['risk_state']:
        if state == current_state:
            count += 1
        else:
            if count >= min_consecutive:
                current_state = state
                count = 1
            else:
                count += 1
        
        states.append(current_state)
        durations.append(count)
    
    group['stable_risk_state'] = states
    group['state_duration'] = durations
    
    return group

df = df.groupby('pump_id', group_keys=False).apply(apply_state_persistence)
print("✓ State persistence applied")

# Generate alerts
df['alert_triggered'] = (
    (df['stable_risk_state'].isin(['WARNING', 'CRITICAL'])) &
    (df['state_duration'] >= 6)  # 30 minutes
).astype(int)

# Summary
print("\n" + "="*80)
print("PREDICTION SUMMARY")
print("="*80)

print(f"\nRisk Score Distribution:")
print(f"  Mean: {df['risk_score'].mean():.4f}")
print(f"  Std:  {df['risk_score'].std():.4f}")
print(f"  Min:  {df['risk_score'].min():.4f}")
print(f"  Max:  {df['risk_score'].max():.4f}")

print(f"\nRisk State Counts:")
print(df['stable_risk_state'].value_counts().sort_index())

print(f"\nTotal Alerts: {df['alert_triggered'].sum():,}")
print(f"Pumps with Alerts: {df[df['alert_triggered']==1]['pump_id'].nunique()}")

# Alert precision
alerts = df[df['alert_triggered'] == 1]
if len(alerts) > 0:
    alert_precision = (alerts['failure_within_48h'].sum() / len(alerts)) * 100
    print(f"\nAlert Precision: {alert_precision:.1f}%")
    print(f"  ({alerts['failure_within_48h'].sum():,} / {len(alerts):,} alerts were correct)")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save full predictions
output_file = 'pump_predictions_full.csv'
df.to_csv(output_file, index=False)
print(f"✓ Full predictions saved to: {output_file}")

# Create alert summary
alert_summary = df[df['alert_triggered']==1].groupby('pump_id').agg({
    'timestamp': ['min', 'max', 'count'],
    'risk_score': 'mean',
    'stable_risk_state': lambda x: x.mode()[0] if len(x) > 0 else 'UNKNOWN',
    'failure_within_48h': 'max'
}).reset_index()

alert_summary.columns = ['pump_id', 'first_alert', 'last_alert', 'alert_count', 
                         'avg_risk_score', 'primary_state', 'actual_failure']

alert_summary.to_csv('alert_summary.csv', index=False)
print(f"✓ Alert summary saved to: alert_summary.csv")

# Create alerts only file
alerts_only = df[df['alert_triggered']==1][
    ['timestamp', 'pump_id', 'risk_score', 'stable_risk_state', 
     'failure_within_48h', 'vibration_mm_s', 'bearing_temperature_f',
     'wire_to_water_efficiency_pct', 'efficiency_slope_24h', 'vibration_slope_24h']
].copy()

alerts_only.to_csv('alerts_only.csv', index=False)
print(f"✓ Alerts only saved to: alerts_only.csv")

print("\n" + "="*80)
print("✓ COMPLETE!")
print("="*80)
print("\nFiles created:")
print("  1. pump_predictions_full.csv - All predictions")
print("  2. alert_summary.csv - Summary by pump")
print("  3. alerts_only.csv - Just the alerts")
print("\nNEXT STEP: Run file 5 to create visualizations")
print("="*80)
