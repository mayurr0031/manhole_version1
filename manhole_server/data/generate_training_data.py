import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

rows = []

# Generate 1000 training samples
for i in range(1000):

    # Randomly decide if this is a flood scenario
    is_flood = random.random() < 0.3  # 30% flood cases

    if is_flood:
        # Flood conditions — high values
        water_level   = random.uniform(70, 100)
        rise_rate     = random.uniform(2.0, 5.0)
        actual_rain   = random.uniform(25, 60)
        forecast_rain = random.uniform(20, 50)
        humidity      = random.uniform(85, 100)
        gas_ppm       = random.uniform(100, 500)
        weather_alert = random.choice([0, 1])
        flood_occurred = 1

    else:
        # Normal conditions — low values
        water_level   = random.uniform(10, 60)
        rise_rate     = random.uniform(0.0, 1.5)
        actual_rain   = random.uniform(0, 15)
        forecast_rain = random.uniform(0, 20)
        humidity      = random.uniform(40, 80)
        gas_ppm       = random.uniform(50, 200)
        weather_alert = 0
        flood_occurred = 0

    rows.append({
        'water_level':   round(water_level, 2),
        'rise_rate':     round(rise_rate, 3),
        'actual_rain':   round(actual_rain, 2),
        'forecast_rain': round(forecast_rain, 2),
        'humidity':      round(humidity, 2),
        'gas_ppm':       round(gas_ppm, 2),
        'weather_alert': weather_alert,
        'flood_occurred': flood_occurred
    })

df = pd.DataFrame(rows)
df.to_csv('data/training_data.csv', index=False)
print(f"Generated {len(df)} training samples")
print(df.head(10))
print("\nFlood cases:", df['flood_occurred'].sum())
print("Normal cases:", (df['flood_occurred']==0).sum())