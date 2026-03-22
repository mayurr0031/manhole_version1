import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,
                              classification_report,
                              confusion_matrix)
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt

print("=" * 50)
print("STEP 1: Loading training data...")
print("=" * 50)

df = pd.read_csv('data/training_data.csv')
print(f"Total samples loaded: {len(df)}")
print(f"Flood cases: {df['flood_occurred'].sum()}")
print(f"Normal cases: {(df['flood_occurred']==0).sum()}")
print("\nSample data:")
print(df.head())

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 2: Preparing features and labels...")
print("=" * 50)

# Features = inputs the model learns from
feature_columns = [
    'water_level',    # current water level in cm
    'rise_rate',      # how fast water is rising cm/min
    'actual_rain',    # rain sensor reading mm
    'forecast_rain',  # weather API forecast mm
    'humidity',       # weather API humidity %
    'gas_ppm',        # gas sensor reading
    'weather_alert'   # weather API alert flag 0 or 1
]

X = df[feature_columns]   # inputs
y = df['flood_occurred']  # output label

print(f"Features used: {feature_columns}")
print(f"Input shape: {X.shape}")

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 3: Splitting data into train and test...")
print("=" * 50)

# 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # keeps flood ratio same in both sets
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 4: Training Random Forest model...")
print("=" * 50)

model = RandomForestClassifier(
    n_estimators=200,     # number of trees
    max_depth=10,         # max depth of each tree
    min_samples_split=5,  # min samples to split a node
    min_samples_leaf=2,   # min samples at leaf node
    random_state=42,
    class_weight='balanced',  # handles unequal flood/normal
    n_jobs=-1             # use all CPU cores
)

print("Training started...")
model.fit(X_train, y_train)
print("Training complete!")

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 5: Evaluating model accuracy...")
print("=" * 50)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nOverall Accuracy: {accuracy*100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred,
      target_names=['Normal', 'Flood']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"                Predicted Normal  Predicted Flood")
print(f"Actual Normal:       {cm[0][0]}              {cm[0][1]}")
print(f"Actual Flood:        {cm[1][0]}              {cm[1][1]}")

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 6: Feature importance...")
print("=" * 50)

importances = model.feature_importances_
for feat, imp in sorted(
    zip(feature_columns, importances),
    key=lambda x: x[1], reverse=True
):
    bar = "█" * int(imp * 50)
    print(f"{feat:20s} {bar} {imp*100:.1f}%")

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 7: Saving trained model...")
print("=" * 50)

joblib.dump(model, 'flood_model.pkl')
print("Model saved as flood_model.pkl")

# Also save feature column names for later use
joblib.dump(feature_columns, 'feature_columns.pkl')
print("Feature columns saved as feature_columns.pkl")

# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 8: Testing with a sample prediction...")
print("=" * 50)

# Simulate a dangerous reading
test_dangerous = pd.DataFrame([{
    'water_level':   82.0,
    'rise_rate':     3.2,
    'actual_rain':   38.0,
    'forecast_rain': 30.0,
    'humidity':      91.0,
    'gas_ppm':       280.0,
    'weather_alert': 1
}])

# Simulate a safe reading
test_safe = pd.DataFrame([{
    'water_level':   25.0,
    'rise_rate':     0.2,
    'actual_rain':   3.0,
    'forecast_rain': 5.0,
    'humidity':      55.0,
    'gas_ppm':       100.0,
    'weather_alert': 0
}])

for label, sample in [("DANGEROUS", test_dangerous),
                       ("SAFE", test_safe)]:
    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0][1] * 100
    result = "FLOOD RISK" if pred == 1 else "NORMAL"
    print(f"{label} reading → {result} "
          f"({prob:.1f}% confidence)")

print("\n✅ Training complete! Ready to use in server.")