# Windows Installation Guide

## ✅ Quick Installation (No C++ Build Tools Required)

### Step 1: Verify Python Version
```powershell
python --version
```
**Recommended**: Python 3.10 or 3.11 (3.12 also works)

### Step 2: Create Virtual Environment (Recommended)
```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 3: Upgrade pip (Important!)
```powershell
python -m pip install --upgrade pip
```

### Step 4: Install Dependencies
```powershell
pip install -r requirements.txt
```

This should complete in 1-2 minutes without requiring C++ build tools!

## 🔧 Troubleshooting

### If pip install fails:

**Option 1: Install packages one by one**
```powershell
pip install flask
pip install numpy
pip install pandas
pip install scikit-learn
pip install matplotlib
pip install joblib
```

**Option 2: Use pre-built wheels**
```powershell
pip install --only-binary :all: -r requirements.txt
```

**Option 3: Install specific versions**
```powershell
pip install flask==3.0.0 numpy==1.24.3 pandas==2.1.0 scikit-learn==1.3.0 matplotlib==3.7.2 joblib==1.3.2
```

### If you get "Microsoft Visual C++ required" error:

1. **Use pre-built wheels** (recommended):
   ```powershell
   pip install --only-binary :all: -r requirements.txt
   ```

2. **Or install from conda** (if you have Anaconda):
   ```powershell
   conda install flask numpy pandas scikit-learn matplotlib joblib
   ```

## ✅ Verify Installation

```powershell
python -c "import flask, numpy, pandas, sklearn, matplotlib, joblib; print('All packages installed successfully!')"
```

## 🚀 Run the Application

```powershell
python app.py
```

Then open: `http://127.0.0.1:5000`

## 📝 Notes

- All packages use pre-built wheels (no compilation needed)
- Compatible with Python 3.8-3.12
- No Visual C++ Build Tools required
- Fast installation (1-2 minutes)
