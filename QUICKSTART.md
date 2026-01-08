# Quick Start Guide

## 🚀 Getting Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application
```bash
python app.py
```

### Step 3: Open Browser
Navigate to: `http://127.0.0.1:5000`

## 📋 What to Expect

When you run `python app.py`:
1. The system will initialize and generate synthetic data for three user types
2. Models will be trained (Centralized and Federated)
3. The Flask server will start on port 5000
4. You'll see initialization messages in the console

## 🎯 Try These Features

### 1. Dashboard (`/`)
- View system status
- See model accuracies
- Monitor drift detection status

### 2. Upload & Predict (`/upload`)
- **Single Prediction**: Fill in the form with patient data
- **Batch Prediction**: Upload `sample_data.csv` for batch predictions

### 3. Evaluation (`/evaluation`)
- Compare Centralized vs Federated Learning
- View performance graphs
- Check confusion matrices
- See federated learning progress
- Monitor concept drift detection

## 📁 Sample Data

Use the included `sample_data.csv` file to test batch prediction:
- Contains 50 sample records
- Includes all required columns
- Has target labels for drift detection

## ⚠️ Troubleshooting

### Import Error
```bash
pip install --upgrade -r requirements.txt
```

### Port Already in Use
Edit `app.py` and change the port:
```python
app.run(debug=True, port=5001)
```

### Missing Graphs
- Navigate to `/evaluation` page to generate graphs
- Check that `static/` directory exists and is writable

## 💡 Tips

- First run may take 30-60 seconds for model training
- Upload CSV files with the exact column names (case-sensitive)
- For drift detection, include `target` column in CSV
- Graphs are generated automatically when you visit `/evaluation`

## 🎓 For Academic Projects

This system demonstrates:
- ✅ Federated Learning (FedAvg)
- ✅ Concept Drift Detection (ADWIN)
- ✅ Privacy-Preserving ML
- ✅ Adaptive Model Switching
- ✅ Centralized vs Federated Comparison

Perfect for:
- B.Tech Final Year Projects
- Machine Learning Course Projects
- Research Demonstrations
- Educational Purposes

---

**Ready to go!** Run `python app.py` and start exploring! 🚀
