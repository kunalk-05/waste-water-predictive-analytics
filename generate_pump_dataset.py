"""
FILE 1: GENERATE PUMP FAILURE DATASET
Run this first to create the CSV file
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("GENERATING PUMP FAILURE DATASET")
print("="*80)

# Configuration
np.random.seed(42)
NUM_PUMPS = 50
DAYS = 180
INTERVAL_MINUTES = 5
FAILURE_PROBABILITY = 0.32

# Calculate records
intervals_per_day = int(24 * 60 / INTERVAL_MINUTES)
print(f"\nConfiguration:")
print(f"  Pumps: {NUM_PUMPS}")
print(f"  Duration: {DAYS} days")
print(f"  Interval: {INTERVAL_MINUTES} minutes")
print(f"  Expected records: ~{NUM_PUMPS * DAYS * intervals_per_day:,}")

# Storage
all_data = []

# Generate data
for pump_num in range(1, NUM_PUMPS + 1):
    pump_id = f"PUMP_{pump_num:03d}"
    
    # Will this pump fail?
    will_fail = np.random.random() < FAILURE_PROBABILITY
    
    if will_fail:
        failure_day = np.random.uniform(60, 175)
        failure_mode = np.random.choice([
            'bearing_failure',
            'seal_failure', 
            'impeller_erosion',
            'mechanical_seal'
        ], p=[0.45, 0.30, 0.15, 0.10])
    else:
        failure_day = None
        failure_mode = None
    
    # Pump characteristics
    rated_flow = np.random.uniform(800, 1800)
    rated_power = np.random.uniform(50, 180)
    baseline_efficiency = np.random.uniform(80, 86)
    baseline_vibration = np.random.uniform(1.0, 1.8)
    baseline_temp = np.random.uniform(115, 125)
    
    # Time series
    start_date = datetime(2024, 1, 1)
    
    for day in range(DAYS):
        for interval in range(intervals_per_day):
            
            timestamp = start_date + timedelta(days=day, minutes=interval * INTERVAL_MINUTES)
            
            # Time patterns
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            
            # Demand pattern
            if 6 <= hour < 18:
                demand_factor = 0.85 + 0.15 * np.sin(np.pi * (hour - 6) / 12)
            elif 18 <= hour < 22:
                demand_factor = 0.70 + 0.10 * np.sin(np.pi * (hour - 18) / 4)
            else:
                demand_factor = 0.45 + 0.05 * np.random.random()
            
            # Weekly pattern
            if day_of_week >= 5:
                demand_factor *= 0.85
            
            # Seasonal
            seasonal_factor = 1 + 0.15 * np.sin(2 * np.pi * day / 365)
            demand_factor *= seasonal_factor
            demand_factor *= (1 + np.random.normal(0, 0.05))
            demand_factor = np.clip(demand_factor, 0.4, 1.05)
            
            # Flow
            flow_rate_gpm = rated_flow * demand_factor
            
            # Status
            if flow_rate_gpm > rated_flow * 0.4:
                pump_status = 'ON'
            else:
                pump_status = 'OFF'
                flow_rate_gpm = 0
            
            if pump_status == 'OFF':
                continue
            
            # DEGRADATION
            if will_fail:
                days_to_failure = failure_day - day
                
                if days_to_failure <= 0:
                    pump_status = 'FAULT'
                    continue
                
                if days_to_failure > 30:
                    degradation = 0.98 - 0.001 * (60 - days_to_failure)
                    vib_multiplier = 1.0 + 0.01 * (60 - days_to_failure)
                    temp_increase = 1.0 + 0.5 * (60 - days_to_failure)
                elif days_to_failure > 15:
                    degradation = 0.92 - 0.008 * (30 - days_to_failure)
                    vib_multiplier = 1.3 + 0.05 * (30 - days_to_failure)
                    temp_increase = 5 + 1.0 * (30 - days_to_failure)
                elif days_to_failure > 7:
                    degradation = 0.80 - 0.015 * (15 - days_to_failure)
                    vib_multiplier = 2.0 + 0.15 * (15 - days_to_failure)
                    temp_increase = 20 + 2.0 * (15 - days_to_failure)
                else:
                    degradation = 0.68 - 0.02 * (7 - days_to_failure)
                    vib_multiplier = 3.5 + 0.4 * (7 - days_to_failure)
                    temp_increase = 35 + 4.0 * (7 - days_to_failure)
                
                # Mode adjustments
                if failure_mode == 'bearing_failure':
                    vib_multiplier *= 1.5
                    temp_increase *= 1.3
                elif failure_mode == 'seal_failure':
                    degradation *= 0.95
                    temp_increase *= 1.1
                elif failure_mode == 'impeller_erosion':
                    degradation *= 0.90
                elif failure_mode == 'mechanical_seal':
                    temp_increase *= 1.2
                    degradation *= 0.93
            else:
                degradation = 1.0 - 0.0001 * day
                vib_multiplier = 1.0 + 0.001 * day
                temp_increase = 0.01 * day
            
            # SENSORS
            suction_pressure_psi = 15 + np.random.normal(0, 1.5)
            discharge_pressure_psi = 50 + (flow_rate_gpm / rated_flow) * 80 + np.random.normal(0, 3)
            total_head_ft = (discharge_pressure_psi - suction_pressure_psi) * 2.31
            
            ideal_power = (flow_rate_gpm * total_head_ft * 0.746) / (baseline_efficiency * 39.6)
            power_kw = ideal_power / degradation + np.random.normal(0, 2)
            
            power_factor = 0.85 + np.random.normal(0, 0.02)
            voltage = 460 + np.random.normal(0, 5)
            motor_current_amps = (power_kw * 1000) / (np.sqrt(3) * voltage * power_factor)
            
            if flow_rate_gpm > 0 and power_kw > 0:
                wire_to_water_efficiency_pct = (flow_rate_gpm * total_head_ft * 0.746) / (power_kw * 3960) * 100
            else:
                wire_to_water_efficiency_pct = 0
            
            vibration_mm_s = baseline_vibration * vib_multiplier + np.random.normal(0, 0.2)
            vibration_mm_s = max(0.5, vibration_mm_s)
            
            ambient_temperature_f = 70 + 15 * np.sin(2 * np.pi * day / 365) + np.random.normal(0, 3)
            bearing_temperature_f = baseline_temp + temp_increase + \
                                   (ambient_temperature_f - 70) * 0.2 + \
                                   (flow_rate_gpm / rated_flow) * 5 + \
                                   np.random.normal(0, 2)
            
            vfd_frequency_hz = 30 + (flow_rate_gpm / rated_flow) * 30 + np.random.normal(0, 0.5)
            
            if flow_rate_gpm > 0:
                specific_energy_kwh_per_mg = power_kw / (flow_rate_gpm * 0.001440)
                power_per_gpm = power_kw / flow_rate_gpm
            else:
                specific_energy_kwh_per_mg = 0
                power_per_gpm = 0
            
            load_factor = (flow_rate_gpm / rated_flow) * 100
            
            # LABELS
            if will_fail:
                days_to_failure = failure_day - day
                if 1.0 <= days_to_failure <= 2.0:
                    failure_within_48h = 1
                else:
                    failure_within_48h = 0
            else:
                failure_within_48h = 0
            
            eventual_failure = 1 if will_fail else 0
            
            # STORE
            record = {
                'timestamp': timestamp,
                'pump_id': pump_id,
                'flow_rate_gpm': round(flow_rate_gpm, 2),
                'discharge_pressure_psi': round(discharge_pressure_psi, 2),
                'suction_pressure_psi': round(suction_pressure_psi, 2),
                'power_kw': round(power_kw, 2),
                'motor_current_amps': round(motor_current_amps, 2),
                'vibration_mm_s': round(vibration_mm_s, 3),
                'bearing_temperature_f': round(bearing_temperature_f, 2),
                'vfd_frequency_hz': round(vfd_frequency_hz, 2),
                'pump_status': pump_status,
                'ambient_temperature_f': round(ambient_temperature_f, 2),
                'total_head_ft': round(total_head_ft, 2),
                'wire_to_water_efficiency_pct': round(wire_to_water_efficiency_pct, 2),
                'specific_energy_kwh_per_mg': round(specific_energy_kwh_per_mg, 4),
                'power_per_gpm': round(power_per_gpm, 4),
                'load_factor': round(load_factor, 2),
                'failure_within_48h': failure_within_48h,
                'eventual_failure': eventual_failure,
                'failure_mode': failure_mode if will_fail else 'none'
            }
            
            all_data.append(record)
    
    if pump_num % 10 == 0:
        print(f"  Generated {pump_num}/{NUM_PUMPS} pumps...")

# Create DataFrame
df = pd.DataFrame(all_data)
df = df.sort_values(['pump_id', 'timestamp']).reset_index(drop=True)

# Summary
print("\n" + "="*80)
print("DATASET SUMMARY")
print("="*80)
print(f"Total records: {len(df):,}")
print(f"Unique pumps: {df['pump_id'].nunique()}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"\nFailure labels:")
print(f"  Positive (failure_within_48h=1): {(df['failure_within_48h']==1).sum():,}")
print(f"  Negative (failure_within_48h=0): {(df['failure_within_48h']==0).sum():,}")
print(f"\nPumps that fail: {(df.groupby('pump_id')['eventual_failure'].max()==1).sum()}")
print(f"Pumps healthy: {(df.groupby('pump_id')['eventual_failure'].max()==0).sum()}")

# Validation
healthy = df[df['failure_within_48h'] == 0]
pre_failure = df[df['failure_within_48h'] == 1]

print("\n" + "="*80)
print("SIGNAL VALIDATION")
print("="*80)
print(f"\nEfficiency:")
print(f"  Healthy: {healthy['wire_to_water_efficiency_pct'].mean():.1f}%")
print(f"  Pre-Failure: {pre_failure['wire_to_water_efficiency_pct'].mean():.1f}%")
print(f"  Drop: {healthy['wire_to_water_efficiency_pct'].mean() - pre_failure['wire_to_water_efficiency_pct'].mean():.1f}%")

print(f"\nVibration:")
print(f"  Healthy: {healthy['vibration_mm_s'].mean():.2f} mm/s")
print(f"  Pre-Failure: {pre_failure['vibration_mm_s'].mean():.2f} mm/s")
print(f"  Increase: {pre_failure['vibration_mm_s'].mean() / healthy['vibration_mm_s'].mean():.1f}x")

print(f"\nTemperature:")
print(f"  Healthy: {healthy['bearing_temperature_f'].mean():.1f}°F")
print(f"  Pre-Failure: {pre_failure['bearing_temperature_f'].mean():.1f}°F")
print(f"  Increase: +{pre_failure['bearing_temperature_f'].mean() - healthy['bearing_temperature_f'].mean():.1f}°F")

# Save
output_file = 'pump_failure_dataset.csv'
df.to_csv(output_file, index=False)

print("\n" + "="*80)
print(f"✓ SUCCESS! Dataset saved to: {output_file}")
print(f"✓ Records: {len(df):,}")
print(f"✓ Columns: {len(df.columns)}")
print("\nNEXT STEP: Run file 2 to add rolling features")
print("="*80)

