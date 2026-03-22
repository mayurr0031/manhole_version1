from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import requests
import os
from database import (create_tables, insert_sensor_reading,
                      insert_prediction, insert_alert,
                      get_recent_readings)

app = Flask(__name__)
CORS(app)

# Load trained AI model
print("Loading AI model...")
model = joblib.load('flood_model.pkl')
feature_columns = joblib.load('feature_columns.pkl')
print("Model loaded successfully!")

# Configuration
WEATHER_API_KEY = "YOUR_OPENWEATHERMAP_API_KEY"
MANHOLE_LAT = 12.9716
MANHOLE_LON = 77.5946

# Alert thresholds
GAS_THRESHOLD    = 300   # ppm
TILT_THRESHOLD   = 1     # 1 = displaced
MIN_SPO2         = 90    # percent
MIN_HEART_RATE   = 50    # bpm
MAX_HEART_RATE   = 120   # bpm
FLOOD_ALERT      = 80    # confidence percent
FLOOD_WARNING    = 50    # confidence percent

# ─────────────────────────────────────────────
def get_weather_data(lat, lon):
    """Fetch live weather forecast from OpenWeatherMap"""
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {
            "lat": lat, "lon": lon,
            "appid": WEATHER_API_KEY,
            "units": "metric"
        }
        response = requests.get(url, params=params, timeout=5)
        data = response.json()

        forecast_rain = data.get('rain', {}).get('1h', 0)
        humidity      = data['main']['humidity']
        weather_alert = 1 if forecast_rain > 20 else 0

        return {
            "forecast_rain": forecast_rain,
            "humidity": humidity,
            "weather_alert": weather_alert
        }
    except Exception as e:
        print(f"Weather API error: {e}")
        # Return default values if API fails
        return {
            "forecast_rain": 0,
            "humidity": 60,
            "weather_alert": 0
        }

# ─────────────────────────────────────────────
def run_flood_prediction(sensor_data, weather_data):
    """Run AI model and return prediction"""

    features = pd.DataFrame([{
        'water_level':   sensor_data['water_level'],
        'rise_rate':     sensor_data['rise_rate'],
        'actual_rain':   sensor_data['rainfall'],
        'forecast_rain': weather_data['forecast_rain'],
        'humidity':      weather_data['humidity'],
        'gas_ppm':       sensor_data['gas_ppm'],
        'weather_alert': weather_data['weather_alert']
    }])

    # Get prediction and confidence
    prediction  = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1] * 100

    # Determine action
    if probability >= FLOOD_ALERT:
        action = "EVACUATE"
    elif probability >= FLOOD_WARNING:
        action = "MONITOR"
    else:
        action = "NORMAL"

    return {
        "flood_risk":  bool(prediction),
        "confidence":  round(probability, 1),
        "action":      action
    }

# ─────────────────────────────────────────────
def check_all_alerts(sensor_data, prediction,
                     manhole_id):
    """Check all conditions and generate alerts"""
    alerts = []

    # Alert 1: Flood risk
    if prediction['flood_risk']:
        msg = (f"FLOOD ALERT: Manhole {manhole_id} — "
               f"Risk {prediction['confidence']}% — "
               f"Action: {prediction['action']}")
        alerts.append(('FLOOD', msg))
        insert_alert(manhole_id, 'FLOOD', msg)

    # Alert 2: Toxic gas
    if sensor_data['gas_ppm'] > GAS_THRESHOLD:
        msg = (f"GAS ALERT: Toxic gas detected at "
               f"{manhole_id} — "
               f"{sensor_data['gas_ppm']} ppm")
        alerts.append(('GAS', msg))
        insert_alert(manhole_id, 'GAS', msg)

    # Alert 3: Manhole cover displaced
    if sensor_data['tilt'] == TILT_THRESHOLD:
        msg = (f"TILT ALERT: Manhole cover displaced "
               f"at {manhole_id}")
        alerts.append(('TILT', msg))
        insert_alert(manhole_id, 'TILT', msg)

    # Alert 4: Worker health
    hr   = sensor_data.get('heart_rate', 75)
    spo2 = sensor_data.get('spo2', 98)
    if spo2 < MIN_SPO2 or hr < MIN_HEART_RATE or \
       hr > MAX_HEART_RATE:
        msg = (f"HEALTH ALERT: Worker at {manhole_id} — "
               f"HR: {hr} bpm — SpO2: {spo2}%")
        alerts.append(('HEALTH', msg))
        insert_alert(manhole_id, 'HEALTH', msg)

    return alerts

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/data', methods=['POST'])
def receive_sensor_data():
    """Main endpoint — ESP32 sends data here"""

    data = request.json
    manhole_id = data.get('manhole_id', 'MH-001')

    print(f"\n[{manhole_id}] Data received: {data}")

    # Step 1: Save to database
    insert_sensor_reading(data)

    # Step 2: Get weather data
    weather = get_weather_data(MANHOLE_LAT, MANHOLE_LON)
    print(f"Weather: {weather}")

    # Step 3: Run AI prediction
    prediction = run_flood_prediction(data, weather)
    print(f"Prediction: {prediction}")

    # Step 4: Save prediction
    insert_prediction(
        manhole_id,
        int(prediction['flood_risk']),
        prediction['confidence'],
        prediction['action'],
        weather['forecast_rain'],
        weather['humidity']
    )

    # Step 5: Check all alerts
    alerts = check_all_alerts(data, prediction,
                               manhole_id)
    if alerts:
        print(f"ALERTS TRIGGERED: {alerts}")

    # Step 6: Return result to ESP32
    return jsonify({
        "status":      "success",
        "flood_risk":  prediction['flood_risk'],
        "confidence":  prediction['confidence'],
        "action":      prediction['action'],
        "alerts":      [a[0] for a in alerts],
        "weather":     weather
    })

@app.route('/health', methods=['POST'])
def receive_health_data():
    """Endpoint for worker health data from Unit 2"""

    data = request.json
    manhole_id = data.get('manhole_id', 'MH-001')
    heart_rate = data.get('heart_rate', 0)
    spo2       = data.get('spo2', 0)
    emergency  = data.get('emergency', False)

    if emergency:
        msg = (f"EMERGENCY: Worker at {manhole_id} — "
               f"HR: {heart_rate} bpm — SpO2: {spo2}%")
        insert_alert(manhole_id, 'HEALTH_EMERGENCY', msg)
        print(f"HEALTH EMERGENCY: {msg}")

    return jsonify({"status": "received"})

@app.route('/readings/<manhole_id>', methods=['GET'])
def get_readings(manhole_id):
    """Get recent readings for a manhole"""
    readings = get_recent_readings(manhole_id)
    return jsonify(readings)

@app.route('/status', methods=['GET'])
def server_status():
    """Check if server is running"""
    return jsonify({
        "status":  "running",
        "model":   "loaded",
        "message": "Smart Manhole Server is active"
    })

# ─────────────────────────────────────────────
if __name__ == '__main__':
    create_tables()
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
    