
from flask import Flask, jsonify, request
from src.utils.db import MongoDBClient
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

app = Flask(__name__)
db = MongoDBClient()

@app.route('/predict', methods=['GET'])
def predict():
    """Returns the next 3 days forecast as JSON."""
    model = db.load_model("best_aqi_model")
    df = db.get_features()
    
    if not model or df.empty:
        return jsonify({"error": "Model or data not available"}), 500
        
    last_row = df.iloc[-1]
    future_dates = [datetime.now() + timedelta(hours=i) for i in range(1, 73)]
    
    preds = []
    current_state = last_row.copy()
    
    # Feature columns in order
    feature_cols = ['co', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'hour', 'day_of_week', 'aqi_change_rate', 'aqi_lag_1']
    
    for date in future_dates:
        current_state['hour'] = date.hour
        current_state['day_of_week'] = date.weekday()
        
        input_feat = current_state[feature_cols].values.reshape(1, -1)
        p = model.predict(input_feat)[0]
        preds.append({
            "timestamp": date.isoformat(),
            "predicted_aqi": float(p)
        })
        
        # update state
        current_state['aqi_lag_1'] = p
        current_state['aqi_change_rate'] = p - current_state['aqi']

    return jsonify({
        "city": "Hyderabad, Pakistan",
        "forecast": preds,
        "model_used": "Registry:best_aqi_model"
    })

@app.route('/metrics', methods=['GET'])
def metrics():
    doc = db.db["model_metrics"].find_one({"type": "latest_evaluation"})
    if doc:
        # Convert bson types to json serializable
        doc['_id'] = str(doc['_id'])
        doc['timestamp'] = doc['timestamp'].isoformat()
        return jsonify(doc)
    return jsonify({"error": "Metrics not found"}), 404

if __name__ == '__main__':
    app.run(port=5000, debug=True)
