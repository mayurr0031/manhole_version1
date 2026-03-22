import sqlite3
from datetime import datetime

def get_connection():
    conn = sqlite3.connect('manholes.db')
    conn.row_factory = sqlite3.Row
    return conn

def create_tables():
    conn = get_connection()
    cursor = conn.cursor()

    # Table 1: stores every sensor reading
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            manhole_id    TEXT NOT NULL,
            water_level   REAL,
            gas_ppm       REAL,
            rainfall      REAL,
            tilt_status   INTEGER,
            rise_rate     REAL,
            heart_rate    INTEGER,
            spo2          INTEGER,
            timestamp     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Table 2: stores AI predictions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            manhole_id    TEXT NOT NULL,
            flood_risk    INTEGER,
            confidence    REAL,
            action        TEXT,
            forecast_rain REAL,
            humidity      REAL,
            timestamp     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Table 3: stores alert history
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            manhole_id    TEXT NOT NULL,
            alert_type    TEXT,
            message       TEXT,
            timestamp     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Table 4: manhole locations and info
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS manholes (
            id            TEXT PRIMARY KEY,
            name          TEXT,
            location      TEXT,
            latitude      REAL,
            longitude     REAL,
            status        TEXT DEFAULT 'NORMAL',
            last_updated  TEXT
        )
    ''')

    # Insert sample manholes
    sample_manholes = [
        ('MH-001', 'Manhole 1', 'MG Road',       12.9716, 77.5946),
        ('MH-002', 'Manhole 2', 'Indiranagar',    12.9784, 77.6408),
        ('MH-003', 'Manhole 3', 'Koramangala',    12.9352, 77.6245),
    ]
    cursor.executemany('''
        INSERT OR IGNORE INTO manholes
        (id, name, location, latitude, longitude)
        VALUES (?, ?, ?, ?, ?)
    ''', sample_manholes)

    conn.commit()
    conn.close()
    print("Database created successfully!")

def insert_sensor_reading(data):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO sensor_readings
        (manhole_id, water_level, gas_ppm, rainfall,
         tilt_status, rise_rate, heart_rate, spo2)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        data['manhole_id'],
        data['water_level'],
        data['gas_ppm'],
        data['rainfall'],
        data['tilt'],
        data['rise_rate'],
        data.get('heart_rate', 0),
        data.get('spo2', 0)
    ))
    conn.commit()
    conn.close()

def insert_prediction(manhole_id, flood_risk,
                      confidence, action,
                      forecast_rain, humidity):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO predictions
        (manhole_id, flood_risk, confidence,
         action, forecast_rain, humidity)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (manhole_id, flood_risk, confidence,
          action, forecast_rain, humidity))
    conn.commit()
    conn.close()

def insert_alert(manhole_id, alert_type, message):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO alerts
        (manhole_id, alert_type, message)
        VALUES (?, ?, ?)
    ''', (manhole_id, alert_type, message))
    conn.commit()
    conn.close()

def get_recent_readings(manhole_id, limit=10):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT * FROM sensor_readings
        WHERE manhole_id = ?
        ORDER BY timestamp DESC
        LIMIT ?
    ''', (manhole_id, limit))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

# Run this file directly to create tables
if __name__ == '__main__':
    create_tables()