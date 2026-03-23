from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the newly trained Random Forest model (fixes overfitting and outputs strings directly)
model_path = 'random_forest_model.pkl'
with open(model_path, 'rb') as f:
    model = pickle.load(f)

crop_visuals = {
    'apple': {'emoji': '🍎', 'color': '#ef4444'},
    'banana': {'emoji': '🍌', 'color': '#eab308'},
    'blackgram': {'emoji': '🌱', 'color': '#10b981'},
    'chickpea': {'emoji': '🌿', 'color': '#d97706'},
    'coconut': {'emoji': '🥥', 'color': '#d97706'},
    'coffee': {'emoji': '☕', 'color': '#78350f'},
    'cotton': {'emoji': '☁️', 'color': '#f8fafc'},
    'grapes': {'emoji': '🍇', 'color': '#8b5cf6'},
    'jute': {'emoji': '🌾', 'color': '#84cc16'},
    'kidneybeans': {'emoji': '🫘', 'color': '#991b1b'},
    'lentil': {'emoji': '🧆', 'color': '#f59e0b'},
    'maize': {'emoji': '🌽', 'color': '#fef08a'},
    'mango': {'emoji': '🥭', 'color': '#f59e0b'},
    'mothbeans': {'emoji': '🌱', 'color': '#10b981'},
    'mungbean': {'emoji': '🪴', 'color': '#22c55e'},
    'muskmelon': {'emoji': '🍈', 'color': '#fdba74'},
    'orange': {'emoji': '🍊', 'color': '#f97316'},
    'papaya': {'emoji': '🥭', 'color': '#fb923c'},
    'pigeonpeas': {'emoji': '🌱', 'color': '#22c55e'},
    'pomegranate': {'emoji': '🍎', 'color': '#be123c'},
    'rice': {'emoji': '🍚', 'color': '#e2e8f0'},
    'watermelon': {'emoji': '🍉', 'color': '#ef4444'},
}

@app.route('/', methods=['GET'])
def home():
    # Render the input form
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract features from the form
        N = float(request.form.get('N'))
        P = float(request.form.get('P'))
        K = float(request.form.get('K'))
        temperature = float(request.form.get('temperature'))
        humidity = float(request.form.get('humidity'))
        ph = float(request.form.get('ph'))
        rainfall = float(request.form.get('rainfall'))

        # Prepare the feature array
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        
        # Predict using the loaded RF model (natively outputs the string label)
        prediction_raw = model.predict(features)[0]
        predicted_crop = str(prediction_raw).capitalize()
        lower_crop = str(prediction_raw).lower()
        
        # Get matching aesthetics for the crop
        crop_info = crop_visuals.get(lower_crop, {'emoji': '🪴', 'color': '#10b981'})
        
        # Pass inputs back for summary
        user_inputs = {
            'N': N, 'P': P, 'K': K,
            'temperature': temperature, 'humidity': humidity,
            'ph': ph, 'rainfall': rainfall
        }

        return render_template('result.html', prediction=predicted_crop, inputs=user_inputs, crop_info=crop_info)

    except Exception as e:
        return render_template('result.html', error=str(e))
        
if __name__ == '__main__':
    app.run(debug=True, port=5000)
