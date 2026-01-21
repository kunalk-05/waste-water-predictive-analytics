"""
FILE 5: CREATE VISUALIZATIONS (UPDATED FOR NEW MODEL FORMAT)
Run this after the new File 4
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load data
print("\nLoading data...")
df = pd.read_csv('pump_predictions_full.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"Loaded {len(df):,} records")

# Load feature importance
feature_importance = pd.read_csv('feature_importance.csv')

# ==========================
# FIGURE 1: Feature Importance
# ==========================
print("\n1. Creating feature importance chart...")

plt.figure(figsize=(12, 8))
top_features = feature_importance.head(15)
bars = plt.barh(range(len(top_features)), top_features['importance'], color='steelblue', edgecolor='black')
plt.yticks(range(len(top_features)), top_features['feature'], fontsize=10)
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.title('Top 15 Most Important Features for Pump Failure Prediction', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

# Add value labels
for i, (idx, row) in enumerate(top_features.iterrows()):
    plt.text(row['importance'], i, f" {row['importance']:.4f}", 
             va='center', fontsize=9)

plt.tight_layout()
plt.savefig('fig1_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: fig1_feature_importance.png")

# ==========================
# FIGURE 2: Risk Score Distribution
# ==========================
print("\n2. Creating risk score distribution...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Healthy vs Pre-Failure
healthy = df[df['failure_within_48h'] == 0]['risk_score']
pre_failure = df[df['failure_within_48h'] == 1]['risk_score']

axes[0].hist(healthy, bins=50, alpha=0.7, label='Healthy', color='green', edgecolor='black')
axes[0].hist(pre_failure, bins=50, alpha=0.7, label='Pre-Failure (24-48h)', color='red', edgecolor='black')
axes[0].axvline(healthy.mean(), color='darkgreen', linestyle='--', linewidth=2, label=f'Healthy Mean: {healthy.mean():.3f}')
axes[0].axvline(pre_failure.mean(), color='darkred', linestyle='--', linewidth=2, label=f'Pre-Failure Mean: {pre_failure.mean():.3f}')
axes[0].set_xlabel('Risk Score', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
axes[0].set_title('Risk Score Distribution: Healthy vs Pre-Failure', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Risk states
risk_state_counts = df['stable_risk_state'].value_counts()
colors_map = {'NORMAL': 'green', 'WATCH': 'yellow', 'WARNING': 'orange', 'CRITICAL': 'red'}
colors = [colors_map.get(state, 'gray') for state in risk_state_counts.index]

bars = axes[1].bar(range(len(risk_state_counts)), risk_state_counts.values, color=colors, edgecolor='black', linewidth=1.5)
axes[1].set_xticks(range(len(risk_state_counts)))
axes[1].set_xticklabels(risk_state_counts.index, rotation=0, fontsize=11, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[1].set_title('Distribution of Risk States', fontsize=13, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='y')

# Add count labels
for i, bar in enumerate(bars):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('fig2_risk_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: fig2_risk_distribution.png")

# ==========================
# FIGURE 3: Time Series Example (Failing Pump)
# ==========================
print("\n3. Creating time series example...")

# Find a pump with failure
failing_pumps = df[df['failure_within_48h'] == 1]['pump_id'].unique()
if len(failing_pumps) > 0:
    example_pump = failing_pumps[0]
    pump_data = df[df['pump_id'] == example_pump].sort_values('timestamp')
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    # Risk score
    axes[0].plot(pump_data['timestamp'], pump_data['risk_score'], linewidth=2, color='purple', marker='o', markersize=2)
    axes[0].axhline(y=0.30, color='yellow', linestyle='--', alpha=0.7, linewidth=2, label='WATCH threshold')
    axes[0].axhline(y=0.55, color='orange', linestyle='--', alpha=0.7, linewidth=2, label='WARNING threshold')
    axes[0].axhline(y=0.75, color='red', linestyle='--', alpha=0.7, linewidth=2, label='CRITICAL threshold')
    axes[0].fill_between(pump_data['timestamp'], 0, pump_data['risk_score'], 
                         where=(pump_data['failure_within_48h']==1), 
                         color='red', alpha=0.2, label='24-48h Pre-Failure Window')
    axes[0].set_ylabel('Risk Score', fontsize=11, fontweight='bold')
    axes[0].set_title(f'Pump {example_pump} - Failure Progression Over Time', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 1)
    
    # Efficiency
    axes[1].plot(pump_data['timestamp'], pump_data['wire_to_water_efficiency_pct'], 
                linewidth=2, color='blue', marker='o', markersize=2)
    axes[1].set_ylabel('Efficiency (%)', fontsize=11, fontweight='bold')
    axes[1].set_title('Wire-to-Water Efficiency (Degrading)', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Vibration
    axes[2].plot(pump_data['timestamp'], pump_data['vibration_mm_s'], 
                linewidth=2, color='red', marker='o', markersize=2)
    axes[2].set_ylabel('Vibration (mm/s)', fontsize=11, fontweight='bold')
    axes[2].set_title('Vibration Level (Increasing)', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    # Temperature
    axes[3].plot(pump_data['timestamp'], pump_data['bearing_temperature_f'], 
                linewidth=2, color='orange', marker='o', markersize=2)
    axes[3].set_ylabel('Temperature (°F)', fontsize=11, fontweight='bold')
    axes[3].set_xlabel('Date', fontsize=12, fontweight='bold')
    axes[3].set_title('Bearing Temperature (Rising)', fontsize=12, fontweight='bold')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fig3_time_series_example.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: fig3_time_series_example.png (Pump {example_pump})")
else:
    print("   ⚠ No failing pumps found, skipping time series")

# ==========================
# FIGURE 4: Alert Analysis
# ==========================
print("\n4. Creating alert analysis...")

alerts = df[df['alert_triggered'] == 1].copy()

if len(alerts) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Alerts by pump
    alerts_per_pump = alerts.groupby('pump_id').size().sort_values(ascending=False).head(10)
    bars1 = axes[0, 0].barh(range(len(alerts_per_pump)), alerts_per_pump.values, color='steelblue', edgecolor='black')
    axes[0, 0].set_yticks(range(len(alerts_per_pump)))
    axes[0, 0].set_yticklabels(alerts_per_pump.index, fontsize=10)
    axes[0, 0].set_xlabel('Alert Count', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Top 10 Pumps by Alert Count', fontsize=12, fontweight='bold')
    axes[0, 0].invert_yaxis()
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        axes[0, 0].text(width, bar.get_y() + bar.get_height()/2.,
                       f' {int(width)}',
                       ha='left', va='center', fontsize=9)
    
    # Alert precision by pump
    alert_precision_by_pump = alerts.groupby('pump_id').agg({
        'failure_within_48h': ['sum', 'count']
    })
    alert_precision_by_pump.columns = ['correct', 'total']
    alert_precision_by_pump['precision'] = (alert_precision_by_pump['correct'] / 
                                             alert_precision_by_pump['total'] * 100)
    alert_precision_by_pump = alert_precision_by_pump[alert_precision_by_pump['total'] >= 5]  # At least 5 alerts
    alert_precision_by_pump = alert_precision_by_pump.sort_values('precision', ascending=False).head(10)
    
    if len(alert_precision_by_pump) > 0:
        bars2 = axes[0, 1].barh(range(len(alert_precision_by_pump)), 
                        alert_precision_by_pump['precision'].values, 
                        color='coral', edgecolor='black')
        axes[0, 1].set_yticks(range(len(alert_precision_by_pump)))
        axes[0, 1].set_yticklabels(alert_precision_by_pump.index, fontsize=10)
        axes[0, 1].set_xlabel('Precision (%)', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Alert Precision by Pump (Min 5 alerts)', fontsize=12, fontweight='bold')
        axes[0, 1].invert_yaxis()
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        axes[0, 1].set_xlim(0, 100)
        
        # Add percentage labels
        for i, bar in enumerate(bars2):
            width = bar.get_width()
            axes[0, 1].text(width, bar.get_y() + bar.get_height()/2.,
                           f' {width:.1f}%',
                           ha='left', va='center', fontsize=9)
    else:
        axes[0, 1].text(0.5, 0.5, 'Insufficient data\n(Need 5+ alerts per pump)', 
                       ha='center', va='center', transform=axes[0, 1].transAxes, fontsize=12)
    
    # Alerts over time
    alerts['date'] = alerts['timestamp'].dt.date
    alerts_by_date = alerts.groupby('date').size()
    axes[1, 0].plot(alerts_by_date.index, alerts_by_date.values, 
                    marker='o', linewidth=2, markersize=6, color='darkred')
    axes[1, 0].fill_between(alerts_by_date.index, alerts_by_date.values, alpha=0.3, color='red')
    axes[1, 0].set_xlabel('Date', fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel('Alert Count', fontsize=11, fontweight='bold')
    axes[1, 0].set_title('Alerts Over Time', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Risk score at alert time
    axes[1, 1].hist(alerts['risk_score'], bins=30, color='purple', 
                    edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(alerts['risk_score'].mean(), color='red', linestyle='--', 
                      linewidth=2, label=f'Mean: {alerts["risk_score"].mean():.3f}')
    axes[1, 1].set_xlabel('Risk Score', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Risk Score Distribution at Alert Time', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fig4_alert_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: fig4_alert_analysis.png")
else:
    print("   ⚠ No alerts found, skipping alert analysis")

# ==========================
# FIGURE 5: Sensor Comparison (Healthy vs Pre-Failure)
# ==========================
print("\n5. Creating sensor comparison...")

healthy_sample = df[df['failure_within_48h'] == 0].sample(n=min(10000, len(df[df['failure_within_48h'] == 0])), random_state=42)
pre_failure_sample = df[df['failure_within_48h'] == 1]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Efficiency
axes[0, 0].scatter(range(len(healthy_sample)), healthy_sample['wire_to_water_efficiency_pct'], 
                  alpha=0.3, s=2, label='Healthy', color='green')
axes[0, 0].scatter(range(len(pre_failure_sample)), pre_failure_sample['wire_to_water_efficiency_pct'], 
                  alpha=0.8, s=10, label='Pre-Failure', color='red', marker='x')
axes[0, 0].axhline(healthy_sample['wire_to_water_efficiency_pct'].mean(), 
                  color='darkgreen', linestyle='--', linewidth=2, alpha=0.7)
axes[0, 0].axhline(pre_failure_sample['wire_to_water_efficiency_pct'].mean(), 
                  color='darkred', linestyle='--', linewidth=2, alpha=0.7)
axes[0, 0].set_ylabel('Efficiency (%)', fontsize=11, fontweight='bold')
axes[0, 0].set_title('Wire-to-Water Efficiency Comparison', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_xlabel('Sample Index', fontsize=10)

# Vibration
axes[0, 1].scatter(range(len(healthy_sample)), healthy_sample['vibration_mm_s'], 
                  alpha=0.3, s=2, label='Healthy', color='green')
axes[0, 1].scatter(range(len(pre_failure_sample)), pre_failure_sample['vibration_mm_s'], 
                  alpha=0.8, s=10, label='Pre-Failure', color='red', marker='x')
axes[0, 1].axhline(healthy_sample['vibration_mm_s'].mean(), 
                  color='darkgreen', linestyle='--', linewidth=2, alpha=0.7)
axes[0, 1].axhline(pre_failure_sample['vibration_mm_s'].mean(), 
                  color='darkred', linestyle='--', linewidth=2, alpha=0.7)
axes[0, 1].set_ylabel('Vibration (mm/s)', fontsize=11, fontweight='bold')
axes[0, 1].set_title('Vibration Comparison', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_xlabel('Sample Index', fontsize=10)

# Temperature
axes[1, 0].scatter(range(len(healthy_sample)), healthy_sample['bearing_temperature_f'], 
                  alpha=0.3, s=2, label='Healthy', color='green')
axes[1, 0].scatter(range(len(pre_failure_sample)), pre_failure_sample['bearing_temperature_f'], 
                  alpha=0.8, s=10, label='Pre-Failure', color='red', marker='x')
axes[1, 0].axhline(healthy_sample['bearing_temperature_f'].mean(), 
                  color='darkgreen', linestyle='--', linewidth=2, alpha=0.7)
axes[1, 0].axhline(pre_failure_sample['bearing_temperature_f'].mean(), 
                  color='darkred', linestyle='--', linewidth=2, alpha=0.7)
axes[1, 0].set_ylabel('Temperature (°F)', fontsize=11, fontweight='bold')
axes[1, 0].set_xlabel('Sample Index', fontsize=10, fontweight='bold')
axes[1, 0].set_title('Bearing Temperature Comparison', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Efficiency slope
axes[1, 1].scatter(range(len(healthy_sample)), healthy_sample['efficiency_slope_24h'], 
                  alpha=0.3, s=2, label='Healthy', color='green')
axes[1, 1].scatter(range(len(pre_failure_sample)), pre_failure_sample['efficiency_slope_24h'], 
                  alpha=0.8, s=10, label='Pre-Failure', color='red', marker='x')
axes[1, 1].axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
axes[1, 1].axhline(healthy_sample['efficiency_slope_24h'].mean(), 
                  color='darkgreen', linestyle='--', linewidth=2, alpha=0.7)
axes[1, 1].axhline(pre_failure_sample['efficiency_slope_24h'].mean(), 
                  color='darkred', linestyle='--', linewidth=2, alpha=0.7)
axes[1, 1].set_ylabel('Efficiency Slope (24h)', fontsize=11, fontweight='bold')
axes[1, 1].set_xlabel('Sample Index', fontsize=10, fontweight='bold')
axes[1, 1].set_title('Efficiency Trend Comparison (Negative = Degrading)', fontsize=12, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig5_sensor_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: fig5_sensor_comparison.png")

# ==========================
# SUMMARY STATISTICS
# ==========================
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

print("\nHealthy vs Pre-Failure Comparison:")
print(f"\nEfficiency:")
print(f"  Healthy:     {healthy_sample['wire_to_water_efficiency_pct'].mean():.2f}% ± {healthy_sample['wire_to_water_efficiency_pct'].std():.2f}")
print(f"  Pre-Failure: {pre_failure_sample['wire_to_water_efficiency_pct'].mean():.2f}% ± {pre_failure_sample['wire_to_water_efficiency_pct'].std():.2f}")
print(f"  Difference:  {healthy_sample['wire_to_water_efficiency_pct'].mean() - pre_failure_sample['wire_to_water_efficiency_pct'].mean():.2f}%")

print(f"\nVibration:")
print(f"  Healthy:     {healthy_sample['vibration_mm_s'].mean():.2f} mm/s ± {healthy_sample['vibration_mm_s'].std():.2f}")
print(f"  Pre-Failure: {pre_failure_sample['vibration_mm_s'].mean():.2f} mm/s ± {pre_failure_sample['vibration_mm_s'].std():.2f}")
print(f"  Multiplier:  {pre_failure_sample['vibration_mm_s'].mean() / healthy_sample['vibration_mm_s'].mean():.2f}x")

print(f"\nTemperature:")
print(f"  Healthy:     {healthy_sample['bearing_temperature_f'].mean():.1f}°F ± {healthy_sample['bearing_temperature_f'].std():.1f}")
print(f"  Pre-Failure: {pre_failure_sample['bearing_temperature_f'].mean():.1f}°F ± {pre_failure_sample['bearing_temperature_f'].std():.1f}")
print(f"  Increase:    +{pre_failure_sample['bearing_temperature_f'].mean() - healthy_sample['bearing_temperature_f'].mean():.1f}°F")

print(f"\nEfficiency Slope:")
print(f"  Healthy:     {healthy_sample['efficiency_slope_24h'].mean():.4f}")
print(f"  Pre-Failure: {pre_failure_sample['efficiency_slope_24h'].mean():.4f}")

# ==========================
# FINAL SUMMARY
# ==========================
print("\n" + "="*80)
print("VISUALIZATION SUMMARY")
print("="*80)
print("\nCreated 5 visualizations:")
print("  1. fig1_feature_importance.png - Top 15 predictive features")
print("  2. fig2_risk_distribution.png - Risk scores and states")
print("  3. fig3_time_series_example.png - Example pump failure progression")
print("  4. fig4_alert_analysis.png - Alert statistics and precision")
print("  5. fig5_sensor_comparison.png - Healthy vs Pre-Failure sensor patterns")

print("\n" + "="*80)
print("✅ ALL COMPLETE!")
print("="*80)
print("\nYou now have:")
print("  ✓ Dataset: pump_failure_dataset_with_features.csv")
print("  ✓ Predictions: pump_predictions_full.csv")
print("  ✓ Alerts: alerts_only.csv")
print("  ✓ Alert Summary: alert_summary.csv")
print("  ✓ Models: ensemble_model.pkl, scaler.pkl")
print("  ✓ Visualizations: 5 PNG files")
print("\n🚀 READY TO IMPORT INTO SAS VIYA!")
print("\nNext steps:")
print("  1. Review the 5 PNG visualizations")
print("  2. Check alerts_only.csv for pump warnings")
print("  3. Import pump_predictions_full.csv to SAS Model Studio")
print("  4. Build dashboards in SAS Visual Analytics")
print("="*80)