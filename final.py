import asyncio
import random
import pandas as pd
import sqlite3
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import joblib
import warnings
from fastapi.responses import HTMLResponse
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
import json
import numpy as np

# Suppress sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Global variables
db_connection = None
scaler = None
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events"""
    global db_connection, scaler, model
    
    try:
        # Load scaler and model
        scaler = joblib.load("scaler.joblib")
        model = joblib.load("rf_model.joblib")
        print("✅ Scaler and model loaded successfully")
        
        # Database setup
        db_connection = sqlite3.connect("sensor_data.db", check_same_thread=False)
        cursor = db_connection.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ph REAL,
            Hardness REAL,
            Solids REAL,
            Chloramines REAL,
            Sulfate REAL,
            Conductivity REAL,
            Organic_carbon REAL,
            Trihalomethanes REAL,
            Turbidity REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        db_connection.commit()
        print("✅ Database initialized")
        
    except Exception as e:
        print(f"❌ Startup error: {e}")
        raise
    
    yield
    
    if db_connection:
        db_connection.close()
        print("✅ Database connection closed")

app = FastAPI(lifespan=lifespan)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ConnectionManager:
    def __init__(self):
        self.active_connections = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"✅ Client connected. Total: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"❌ Client disconnected. Total: {len(self.active_connections)}")

manager = ConnectionManager()

@app.get("/")
async def get_dashboard():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>Dashboard HTML file not found</h1>", status_code=404)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    risk_map = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}

    try:
        while True:
            # Random scenario
            scenario_type = random.choices(["low", "medium", "high"], weights=[0.3, 0.4, 0.3], k=1)[0]

            if scenario_type == "low":
                sensors = {
                    'ph': round(random.uniform(6.5, 7.2), 2),
                    'Hardness': round(random.uniform(50, 150), 2),
                    'Solids': round(random.uniform(200, 500), 2),
                    'Chloramines': round(random.uniform(0.1, 2.0), 2),
                    'Sulfate': round(random.uniform(100, 200), 2),
                    'Conductivity': round(random.uniform(200, 500), 2),
                    'Organic_carbon': round(random.uniform(1, 10), 2),
                    'Trihalomethanes': round(random.uniform(10, 50), 2),
                    'Turbidity': round(random.uniform(1, 2), 2)
                }
            elif scenario_type == "medium":
                sensors = {
                    'ph': round(random.uniform(7.2, 7.8), 2),
                    'Hardness': round(random.uniform(150, 250), 2),
                    'Solids': round(random.uniform(500, 700), 2),
                    'Chloramines': round(random.uniform(2.0, 3.5), 2),
                    'Sulfate': round(random.uniform(200, 300), 2),
                    'Conductivity': round(random.uniform(500, 700), 2),
                    'Organic_carbon': round(random.uniform(10, 15), 2),
                    'Trihalomethanes': round(random.uniform(50, 70), 2),
                    'Turbidity': round(random.uniform(2, 4), 2)
                }
            else:  # high
                sensors = {
                    'ph': round(random.uniform(7.8, 9.0), 2),
                    'Hardness': round(random.uniform(250, 400), 2),
                    'Solids': round(random.uniform(700, 1200), 2),
                    'Chloramines': round(random.uniform(3.5, 6.0), 2),
                    'Sulfate': round(random.uniform(300, 600), 2),
                    'Conductivity': round(random.uniform(700, 1200), 2),
                    'Organic_carbon': round(random.uniform(15, 30), 2),
                    'Trihalomethanes': round(random.uniform(70, 150), 2),
                    'Turbidity': round(random.uniform(4, 10), 2)
                }

            # Introduce occasional anomalies
            if random.random() < 0.1:
                key = random.choice(list(sensors.keys()))
                sensors[key] *= random.uniform(1.5, 3)
                sensors[key] = round(sensors[key], 2)

            numeric_prediction = None
            risk_level = "Medium Risk"
            confidence = None

            try:
                # Save to DB
                if db_connection:
                    cursor = db_connection.cursor()
                    cursor.execute("""
                        INSERT INTO sensor_readings 
                        (ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, tuple(sensors.values()))
                    db_connection.commit()

                # Prepare DataFrame
                features_df = pd.DataFrame([sensors])
                features_df = features_df[model.feature_names_in_].apply(pd.to_numeric, errors='coerce')

                # Scale features
                scaled_features = scaler.transform(features_df)

                # Predict
                pred_value = model.predict(scaled_features)[0]

                # Predict probability (confidence)
                proba = model.predict_proba(scaled_features)[0]
                confidence = float(np.max(proba))

                # Convert prediction to risk_level
                if isinstance(pred_value, (int, float, np.integer, np.floating)):
                    numeric_prediction = int(pred_value)
                    risk_level = risk_map.get(numeric_prediction, "Medium Risk")
                elif isinstance(pred_value, str):
                    numeric_prediction = None
                    risk_level = pred_value
                else:
                    numeric_prediction = None
                    risk_level = "Medium Risk"

                print("Sensors:", sensors)
                print("Prediction value:", pred_value)
                print("Risk level:", risk_level)
                print("Confidence:", confidence)

            except Exception as e:
                print(f"❌ Processing error: {e}")

            # Alerts logic
            alerts = []
            if risk_level == "High Risk":
                alerts.append({
                    "id": "1",
                    "message": "⚠️ Poor water quality detected",
                    "location": "Your area",
                    "riskLevel": risk_level,
                    "createdAt": pd.Timestamp.now().isoformat()
                })

            # Send data
            response_data = {
                "sensors": sensors,
                "prediction_value": numeric_prediction,
                "riskLevel": risk_level,
                "confidence": confidence,
                "alerts": alerts,
                "timestamp": pd.Timestamp.now().isoformat()
            }

            try:
                await websocket.send_text(json.dumps(response_data))
            except Exception as e:
                print(f"❌ Send error: {e}")
                break

            await asyncio.sleep(2)

    except WebSocketDisconnect:
        print("Client disconnected normally")
    finally:
        manager.disconnect(websocket)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "active_connections": len(manager.active_connections),
        "model_loaded": scaler is not None and model is not None
    }
