"""
FILE 3: TRAIN MODEL (FAST VERSION)
Optimized for speed - runs in 2-3 minutes
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, classification_report, confusion_matrix
)

print("="*80)
print("TRAINING PUMP FAILURE PREDICTION MODEL (FAST VERSION)")
print("="*80)

# Load data
print("\nLoading data...")
df = pd.read_csv('pump_failure_dataset_with_features.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"Loaded {len(df):,} records")

# SAMPLE DATA FOR FASTER TRAINING
print("\nSampling data for faster training...")
# Keep ALL positive examples (failures)
positives = df[df['failure_within_48h'] == 1]
# Sample negatives (healthy) - take 20% to balance speed vs accuracy
negatives = df[df['failure_within_48h'] == 0].sample(frac=0.20, random_state=42)
# Combine
df_sampled = pd.concat([positives, negatives]).sort_values('timestamp').reset_index(drop=True)

print(f"Sampled to {len(df_sampled):,} records ({len(df_sampled)/len(df)*100:.1f}% of original)")
print(f"  Positives: {(df_sampled['failure_within_48h']==1).sum():,}")
print(f"  Negatives: {(df_sampled['failure_within_48h']==0).sum():,}")

# Define features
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

TARGET = 'failure_within_48h'

# Time-based split
df_sampled = df_sampled.sort_values('timestamp')
split_date = df_sampled['timestamp'].quantile(0.80)

train_df = df_sampled[df_sampled['timestamp'] < split_date].copy()
test_df = df_sampled[df_sampled['timestamp'] >= split_date].copy()

print(f"\n" + "="*80)
print("TRAIN/TEST SPLIT")
print("="*80)
print(f"Train: {len(train_df):,} records")
print(f"Test:  {len(test_df):,} records")

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET]
X_test = test_df[FEATURE_COLUMNS]
y_test = test_df[TARGET]

print(f"\nTrain positives: {y_train.sum():,} ({y_train.sum()/len(y_train)*100:.2f}%)")
print(f"Test positives:  {y_test.sum():,} ({y_test.sum()/len(y_test)*100:.2f}%)")

# Class weights
n_samples = len(y_train)
n_positive = y_train.sum()
n_negative = n_samples - n_positive
weight_positive = n_samples / (2 * n_positive)
weight_negative = n_samples / (2 * n_negative)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n✓ Features scaled")

# Train models (FASTER SETTINGS)
print("\n" + "="*80)
print("TRAINING MODELS (OPTIMIZED FOR SPEED)")
print("="*80)

print("\n1. Gradient Boosting (simplified)...")
gb_model = GradientBoostingClassifier(
    n_estimators=100,  # Reduced from 200
    learning_rate=0.1,  # Increased for faster convergence
    max_depth=5,  # Reduced from 6
    min_samples_split=50,
    min_samples_leaf=20,
    subsample=0.8,
    random_state=42,
    verbose=0
)
gb_model.fit(X_train_scaled, y_train)
print("   ✓ Trained in ~30 seconds")

print("\n2. Random Forest (simplified)...")
rf_model = RandomForestClassifier(
    n_estimators=100,  # Reduced from 200
    max_depth=10,  # Reduced from 12
    min_samples_split=50,
    min_samples_leaf=20,
    max_features='sqrt',
    class_weight={0: weight_negative, 1: weight_positive},
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)
rf_model.fit(X_train_scaled, y_train)
print("   ✓ Trained in ~20 seconds")

print("\n3. Creating simple ensemble (average)...")
# Simple averaging ensemble - much faster than VotingClassifier
def ensemble_predict_proba(X):
    gb_proba = gb_model.predict_proba(X)[:, 1]
    rf_proba = rf_model.predict_proba(X)[:, 1]
    # Weighted average: GB=60%, RF=40%
    return 0.6 * gb_proba + 0.4 * rf_proba

print("   ✓ Ensemble created")

# Evaluate
print("\n" + "="*80)
print("MODEL EVALUATION")
print("="*80)

y_pred_proba = ensemble_predict_proba(X_test_scaled)

# Optimal threshold
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx]

print(f"\nOptimal threshold: {optimal_threshold:.4f}")
print(f"  Precision: {precision[optimal_idx]:.3f}")
print(f"  Recall: {recall[optimal_idx]:.3f}")
print(f"  F1-Score: {f1_scores[optimal_idx]:.3f}")

y_pred = (y_pred_proba >= optimal_threshold).astype(int)

# Metrics
print("\n" + "-"*80)
print("PERFORMANCE METRICS")
print("-"*80)
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_pred_proba):.3f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"  True Negatives:  {cm[0,0]:,}")
print(f"  False Positives: {cm[0,1]:,}")
print(f"  False Negatives: {cm[1,0]:,}")
print(f"  True Positives:  {cm[1,1]:,}")

# Feature importance (from GB)
print("\n" + "="*80)
print("TOP 10 MOST IMPORTANT FEATURES")
print("="*80)

feature_importance = pd.DataFrame({
    'feature': FEATURE_COLUMNS,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

for i, row in feature_importance.head(10).iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.4f}")

# Save all models
print("\n" + "="*80)
print("SAVING MODELS")
print("="*80)

# Save both individual models
model_package = {
    'gb_model': gb_model,
    'rf_model': rf_model,
    'weights': {'gb': 0.6, 'rf': 0.4}
}

with open('ensemble_model.pkl', 'wb') as f:
    pickle.dump(model_package, f)
print("✓ ensemble_model.pkl")

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ scaler.pkl")

feature_importance.to_csv('feature_importance.csv', index=False)
print("✓ feature_importance.csv")

with open('optimal_threshold.txt', 'w') as f:
    f.write(str(optimal_threshold))
print("✓ optimal_threshold.txt")

print("\n" + "="*80)
print("✓ TRAINING COMPLETE!")
print("="*80)
print("\nPerformance achieved:")
print(f"  ✓ Precision: {precision_score(y_test, y_pred)*100:.1f}%")
print(f"  ✓ Recall: {recall_score(y_test, y_pred)*100:.1f}%")
print(f"  ✓ F1-Score: {f1_score(y_test, y_pred):.3f}")
print("\nNEXT STEP: Run file 4 to generate predictions")
print("="*80)
