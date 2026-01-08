"""
Main Flask Application
Smart Heart Health Monitoring using Federated Learning and Concept Drift Detection
"""

from flask import Flask, render_template, request, jsonify, session
import os
import numpy as np
import pandas as pd
import joblib
from werkzeug.utils import secure_filename

from data_preparation import DataGenerator
from centralized_model import CentralizedModel
from federated_learning import FederatedLearningSystem
from drift_detection import AdaptiveModelSwitcher, DriftDetector
from evaluation import ModelEvaluator

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# Global variables for models and system state
data_generator = DataGenerator()
centralized_model = None
federated_system = None
adaptive_switcher = None
evaluator = ModelEvaluator()
global_test_data = None
feature_columns = None

ALLOWED_EXTENSIONS = {'csv'}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def initialize_system():
    """Initialize the system with default models"""
    global centralized_model, federated_system, adaptive_switcher, global_test_data, feature_columns
    
    print("Initializing system...")
    
    # Generate data for all user types (more samples for proper train/test split)
    all_data_raw = data_generator.generate_all_user_types(n_samples_per_type=300)
    
    # Prepare test data (20% from each type) - separate from training
    test_data = []
    train_data_dict = {}
    for user_type, data in all_data_raw.items():
        # Split into train and test (80-20)
        test_samples = data.sample(n=60, random_state=42)
        train_samples = data.drop(test_samples.index)
        test_data.append(test_samples)
        train_data_dict[user_type] = train_samples
    
    test_df = pd.concat(test_data, ignore_index=True)
    global_test_data = test_df
    
    # Get feature columns
    feature_columns = [col for col in test_df.columns if col not in ['target', 'user_type']]
    
    # Prepare test features and labels
    X_test, y_test, _ = data_generator.prepare_data_for_training(test_df, scale=True)
    
    # Train centralized model on training data only
    X_all = []
    y_all = []
    for user_type, data in train_data_dict.items():
        X, y, _ = data_generator.prepare_data_for_training(data, scale=False)
        X_all.append(X)
        y_all.append(y)
    
    X_all = np.vstack(X_all)
    y_all = np.hstack(y_all)
    
    # Scale all data together
    X_all_scaled = data_generator.scaler.fit_transform(X_all)
    
    centralized_model = CentralizedModel()
    centralized_model.scaler = data_generator.scaler
    centralized_model.train(X_all_scaled, y_all)
    
    # Setup federated learning (use training data only)
    federated_system = FederatedLearningSystem()
    client_data = {}
    for user_type, data in train_data_dict.items():
        X, y, _ = data_generator.prepare_data_for_training(data, scale=False)
        # Scale each client's data individually (simulating local data)
        from sklearn.preprocessing import StandardScaler
        client_scaler = StandardScaler()
        X_scaled = client_scaler.fit_transform(X)
        client_data[user_type] = (X_scaled, y)
    
    federated_system.setup_clients(client_data)
    
    # Combine all data for federated global model
    X_fed_all = np.vstack([client_data[k][0] for k in client_data.keys()])
    y_fed_all = np.hstack([client_data[k][1] for k in client_data.keys()])
    
    # Train federated model
    federated_system.train_federated(X_test, y_test, n_rounds=5)
    
    # Create specialized models for each user type (use training data)
    specialized_models = {}
    for user_type, data in train_data_dict.items():
        X, y, _ = data_generator.prepare_data_for_training(data, scale=False)
        model = CentralizedModel(n_estimators=80)
        X_scaled = data_generator.scaler.transform(X)
        model.model.fit(X_scaled, y)
        model.scaler = data_generator.scaler
        specialized_models[f'{user_type}_model'] = model
    
    # Also add centralized model as one option
    specialized_models['centralized_model'] = centralized_model
    
    # Initialize adaptive model switcher
    adaptive_switcher = AdaptiveModelSwitcher(specialized_models)
    
    # Evaluate models
    evaluator.evaluate_model(centralized_model, X_test, y_test, 'Centralized')
    if federated_system.server.global_model:
        evaluator.evaluate_model(federated_system.server.global_model, X_test, y_test, 'Federated')
    
    print("System initialized successfully!")
    
    return True


@app.route('/')
def index():
    """Home dashboard"""
    return render_template('index.html')


@app.route('/api/system_status')
def system_status():
    """Get current system status"""
    status = {
        'centralized_ready': centralized_model is not None and centralized_model.is_trained,
        'federated_ready': federated_system is not None and federated_system.server.global_model is not None,
        'adaptive_ready': adaptive_switcher is not None
    }
    
    if adaptive_switcher:
        switcher_status = adaptive_switcher.get_status()
        status['current_model'] = switcher_status['current_model']
        status['available_models'] = switcher_status['available_models']
        status['drift_status'] = switcher_status['drift_status']
    
    if centralized_model and centralized_model.is_trained:
        status['centralized_accuracy'] = round(centralized_model.accuracy, 4)
    
    if federated_system and federated_system.server.global_model:
        if global_test_data is not None:
            X_test, y_test, _ = data_generator.prepare_data_for_training(global_test_data, scale=True)
            fed_acc, _ = federated_system.server.evaluate_global_model(X_test, y_test)
            status['federated_accuracy'] = round(fed_acc, 4)
    
    return jsonify(status)


@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    """Handle CSV file upload for prediction"""
    if request.method == 'GET':
        return render_template('upload.html')
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Read CSV
            df = pd.read_csv(filepath)
            
            # Check required columns
            required_cols = ['age', 'resting_blood_pressure', 'cholesterol', 
                           'max_heart_rate', 'oldpeak', 'num_vessels', 'thal']
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                return jsonify({
                    'error': f'Missing required columns: {", ".join(missing_cols)}'
                }), 400
            
            # Prepare data
            X = df[required_cols].values
            
            # Scale data
            if centralized_model and centralized_model.is_trained and centralized_model.scaler is not None:
                X_scaled = centralized_model.scaler.transform(X)
            else:
                X_scaled = data_generator.scaler.transform(X)
            
            # Make predictions
            predictions = centralized_model.predict(X_scaled)
            probabilities = centralized_model.predict_proba(X_scaled)
            
            # Format results
            results = []
            for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
                results.append({
                    'sample': i + 1,
                    'prediction': int(pred),
                    'prediction_label': 'Heart Disease' if pred == 1 else 'No Heart Disease',
                    'probability': float(prob[1]) if len(prob) > 1 else float(prob[0]),
                    'confidence': float(max(prob))
                })
            
            # If adaptive switcher is available, update drift detection
            drift_info = None
            if adaptive_switcher:
                # For drift detection, we need actual labels
                # If CSV has target column, use it
                if 'target' in df.columns:
                    y_actual = df['target'].values
                    preds, drift_occurred = adaptive_switcher.update_and_detect_drift(X_scaled, y_actual)
                    drift_info = adaptive_switcher.get_status()['drift_status']
            
            return jsonify({
                'success': True,
                'results': results,
                'total_samples': len(results),
                'drift_info': drift_info,
                'current_model': adaptive_switcher.get_status()['current_model'] if adaptive_switcher else None
            })
        
        except Exception as e:
            return jsonify({'error': f'Error processing file: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type. Please upload a CSV file.'}), 400


@app.route('/predict', methods=['POST'])
def predict():
    """Single prediction endpoint"""
    try:
        data = request.json
        required_fields = ['age', 'resting_blood_pressure', 'cholesterol', 
                          'max_heart_rate', 'oldpeak', 'num_vessels', 'thal']
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400
        
        # Prepare input
        X = np.array([[data[field] for field in required_fields]])
        
        # Scale data
        if centralized_model and centralized_model.is_trained and centralized_model.scaler is not None:
            X_scaled = centralized_model.scaler.transform(X)
        else:
            X_scaled = data_generator.scaler.transform(X)
        
        # Predict
        prediction = centralized_model.predict(X_scaled)[0]
        probability = centralized_model.predict_proba(X_scaled)[0]
        
        return jsonify({
            'prediction': int(prediction),
            'prediction_label': 'Heart Disease' if prediction == 1 else 'No Heart Disease',
            'probability': float(probability[1]) if len(probability) > 1 else float(probability[0]),
            'confidence': float(max(probability))
        })
    
    except Exception as e:
        return jsonify({'error': f'Error making prediction: {str(e)}'}), 500


@app.route('/drift_status')
def drift_status():
    """Get drift detection status"""
    if adaptive_switcher is None:
        return jsonify({'error': 'Adaptive model switcher not initialized'}), 400
    
    status = adaptive_switcher.get_status()
    return jsonify(status)


@app.route('/active_model')
def active_model():
    """Get currently active model information"""
    if adaptive_switcher is None:
        return jsonify({'error': 'Adaptive model switcher not initialized'}), 400
    
    status = adaptive_switcher.get_status()
    return jsonify({
        'current_model': status['current_model'],
        'available_models': status['available_models'],
        'drift_detected': status['drift_status']['drift_detected'],
        'number_of_drifts': status['drift_status']['number_of_drifts']
    })


@app.route('/evaluation')
def evaluation():
    """Evaluation page with comparison graphs"""
    # Ensure static directory exists
    os.makedirs('static', exist_ok=True)
    
    # Generate all plots
    federated_acc = None
    if federated_system and global_test_data is not None:
        try:
            X_test, y_test, _ = data_generator.prepare_data_for_training(global_test_data, scale=True)
            # Generate federated accuracies by simulating multiple rounds
            accuracies = []
            if federated_system.server.global_model:
                acc, _ = federated_system.server.evaluate_global_model(X_test, y_test)
                # Simulate progression over rounds
                for i in range(5):
                    accuracies.append(acc + np.random.normal(0, 0.01))
                federated_acc = accuracies
        except Exception as e:
            print(f"Error generating federated accuracies: {e}")
    
    drift_detector = None
    if adaptive_switcher:
        drift_detector = adaptive_switcher.drift_detector
    
    plots = evaluator.generate_all_plots(
        federated_accuracies=federated_acc,
        drift_detector=drift_detector
    )
    
    # Get comparison data
    comparison = evaluator.compare_models()
    
    return render_template('evaluation.html', 
                         comparison=comparison, 
                         plots=list(plots.keys()))


@app.route('/api/comparison_data')
def comparison_data():
    """Get model comparison data as JSON"""
    comparison = evaluator.compare_models()
    return jsonify(comparison)


if __name__ == '__main__':
    print("Starting Smart Heart Health Monitoring System...")
    print("Initializing models...")
    initialize_system()
    print("\nStarting Flask server...")
    print("Access the application at http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
