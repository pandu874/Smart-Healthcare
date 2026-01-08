# Smart Heart Health Monitoring System

A privacy-preserving, adaptive, real-time heart health monitoring system using Federated Learning and Concept Drift Detection.

## 🎯 Project Overview

This system implements:
- **Heart Disease Prediction** using machine learning
- **Federated Learning (FedAvg)** - Client data remains local, only model parameters are shared
- **Concept Drift Detection** using ADWIN algorithm
- **Automatic Model Switching** when drift is detected
- **Three User Types**: Typical, Athletic, and Diver profiles
- **Comparison** between Centralized vs Federated Learning approaches

## 📋 Requirements

- Python 3.8 or higher
- Required packages (see `requirements.txt`)

## 🚀 Installation

### Windows Users (Quick Install - No C++ Build Tools Required)

1. **Open PowerShell in the project directory**

2. **Create virtual environment** (recommended):
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Upgrade pip**:
   ```powershell
   python -m pip install --upgrade pip
   ```

4. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
   
   **Note**: All packages use pre-built wheels - no compilation needed! Installation takes 1-2 minutes.

5. **Or use the batch file**:
   ```powershell
   run_app.bat
   ```

### Linux/Mac Users

1. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Troubleshooting

- **If installation fails**: See `INSTALL_WINDOWS.md` for detailed troubleshooting
- **Python version**: Works with Python 3.8-3.12 (3.10 or 3.11 recommended)
- **No C++ Build Tools needed**: All dependencies use pre-built wheels

## ▶️ Running the Application

1. **Start the Flask server**:
   ```bash
   python app.py
   ```

2. **Access the application**:
   Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

## 📁 Project Structure

```
Healthcare/
├── app.py                      # Main Flask application
├── data_preparation.py         # Data generation and preparation
├── centralized_model.py        # Centralized learning implementation
├── federated_learning.py       # Federated learning (FedAvg) implementation
├── drift_detection.py          # Concept drift detection using ADWIN
├── evaluation.py               # Model evaluation and visualization
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── templates/                  # HTML templates
│   ├── index.html             # Dashboard
│   ├── upload.html            # Upload & prediction page
│   └── evaluation.html        # Evaluation & comparison page
├── static/                     # Static files (graphs, CSS, JS)
├── uploads/                    # Uploaded CSV files
├── models/                     # Saved model files
└── venv/                       # Virtual environment (if created)
```

## 🔧 Key Features

### 1. **Dashboard** (`/`)
- System status monitoring
- Quick access to all features
- Real-time model status updates

### 2. **Upload & Prediction** (`/upload`)
- **Single Prediction**: Input individual patient data
- **Batch Prediction**: Upload CSV file for multiple predictions
- Automatic drift detection on uploaded data

### 3. **Evaluation** (`/evaluation`)
- Performance metrics comparison
- Visualization graphs:
  - Model comparison metrics
  - Confusion matrices
  - Federated learning progress
  - Concept drift detection timeline

## 📊 Data Format

### CSV Upload Format

Required columns:
- `age`: Patient age (numeric)
- `resting_blood_pressure`: Resting blood pressure (numeric)
- `cholesterol`: Cholesterol level (numeric)
- `max_heart_rate`: Maximum heart rate achieved (numeric)
- `oldpeak`: ST depression induced by exercise (numeric)
- `num_vessels`: Number of major vessels (0-3)
- `thal`: Thalassemia (1, 2, or 3)

Optional column:
- `target`: Actual label (0 or 1) - Required for drift detection

### Example CSV:
```csv
age,resting_blood_pressure,cholesterol,max_heart_rate,oldpeak,num_vessels,thal,target
63,145,233,150,2.3,0,1,1
37,130,250,187,3.5,0,2,1
```

## 🔬 Technical Details

### Federated Learning
- **Algorithm**: Federated Averaging (FedAvg)
- **Privacy**: Client data never leaves local devices
- **Aggregation**: Weighted averaging based on sample size
- **Clients**: Three user types (Typical, Athletic, Diver)

### Concept Drift Detection
- **Algorithm**: ADWIN-like (Adaptive Windowing) - Pure Python implementation
- **Sensitivity**: Configurable delta parameter
- **Response**: Automatic model switching when drift detected
- **Monitoring**: Real-time accuracy tracking
- **No External Dependencies**: Implemented without requiring C++ build tools

### Models
- **Algorithm**: Random Forest Classifier
- **Centralized**: Trained on all data
- **Federated**: Aggregated from local models
- **Specialized**: User-type specific models

## 🎓 Use Cases

1. **Healthcare Research**: Privacy-preserving heart disease prediction
2. **Academic Projects**: B.Tech / Final-year project demonstration
3. **Machine Learning Education**: Understanding FL and concept drift
4. **Prototype System**: Foundation for production healthcare applications

## 🔍 API Endpoints

- `GET /` - Dashboard
- `GET /upload` - Upload page
- `POST /upload` - Process CSV file
- `POST /predict` - Single prediction
- `GET /drift_status` - Get drift detection status
- `GET /active_model` - Get active model information
- `GET /evaluation` - Evaluation page
- `GET /api/system_status` - System status JSON
- `GET /api/comparison_data` - Model comparison JSON

## 🐛 Troubleshooting

### Import Errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Verify Python version: `python --version` (should be 3.8+)

### Port Already in Use
- Change port in `app.py`: `app.run(debug=True, port=5001)`

### Missing Directories
- The application will create required directories automatically
- Ensure write permissions in the project folder

### Graph Not Displaying
- Check that `static/` directory exists
- Ensure evaluation has been run to generate graphs

## 📝 Notes

- The system uses synthetic data generation for demonstration
- Real-world deployment would require actual medical data
- Model performance is for educational/demonstration purposes
- Ensure compliance with healthcare data regulations in production

## 🤝 Contributing

This is an educational project. Feel free to modify and extend for your needs.

## 📄 License

This project is provided for educational purposes.

## 👨‍💻 Author

Smart Heart Health Monitoring System
B.Tech / Final Year Project Template

---

**Note**: This system is designed for educational and demonstration purposes. For actual medical diagnosis, consult healthcare professionals.
