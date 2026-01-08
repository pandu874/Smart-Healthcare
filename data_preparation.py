"""
Data Preparation Module
Generates synthetic heart disease prediction data for three user types:
- Typical: Normal lifestyle users
- Athletic: Active users with lower resting heart rates
- Diver: Users with diving experience (different physiological patterns)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataGenerator:
    """Generate synthetic heart disease prediction data for different user types"""
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.scaler = StandardScaler()
    
    def generate_typical_user_data(self, n_samples=500):
        """
        Generate data for typical users with normal lifestyle patterns
        Features: age, resting_blood_pressure, cholesterol, max_heart_rate, 
                 oldpeak, num_vessels, thal
        """
        age = np.random.normal(55, 10, n_samples).clip(30, 80)
        resting_bp = np.random.normal(130, 15, n_samples).clip(90, 200)
        cholesterol = np.random.normal(250, 50, n_samples).clip(100, 400)
        max_heart_rate = np.random.normal(150, 20, n_samples).clip(100, 200)
        oldpeak = np.random.normal(1.0, 1.2, n_samples).clip(0, 5)
        num_vessels = np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.2, 0.15, 0.05])
        thal = np.random.choice([1, 2, 3], n_samples, p=[0.4, 0.4, 0.2])
        
        # Target: Heart disease (1) or No disease (0)
        # Risk factors: higher age, BP, cholesterol, oldpeak increase risk
        risk_score = (age * 0.02 + (resting_bp - 120) * 0.01 + 
                     (cholesterol - 200) * 0.003 + oldpeak * 0.3 + 
                     num_vessels * 0.4 + (thal == 3) * 0.5)
        target = (risk_score + np.random.normal(0, 0.3, n_samples) > 0.5).astype(int)
        
        data = pd.DataFrame({
            'age': age,
            'resting_blood_pressure': resting_bp,
            'cholesterol': cholesterol,
            'max_heart_rate': max_heart_rate,
            'oldpeak': oldpeak,
            'num_vessels': num_vessels,
            'thal': thal,
            'target': target
        })
        
        return data
    
    def generate_athletic_user_data(self, n_samples=500):
        """
        Generate data for athletic users with different patterns:
        - Lower resting BP
        - Higher max heart rate
        - Generally better cardiovascular health
        """
        age = np.random.normal(40, 12, n_samples).clip(25, 65)
        resting_bp = np.random.normal(110, 12, n_samples).clip(85, 150)
        cholesterol = np.random.normal(200, 40, n_samples).clip(100, 350)
        max_heart_rate = np.random.normal(175, 15, n_samples).clip(140, 220)
        oldpeak = np.random.normal(0.5, 0.8, n_samples).clip(0, 3)
        num_vessels = np.random.choice([0, 1, 2, 3], n_samples, p=[0.8, 0.15, 0.04, 0.01])
        thal = np.random.choice([1, 2, 3], n_samples, p=[0.6, 0.35, 0.05])
        
        # Athletic users generally have lower risk
        risk_score = (age * 0.015 + (resting_bp - 120) * 0.01 + 
                     (cholesterol - 200) * 0.003 + oldpeak * 0.25 + 
                     num_vessels * 0.3 + (thal == 3) * 0.4)
        target = (risk_score + np.random.normal(0, 0.25, n_samples) > 0.4).astype(int)
        
        data = pd.DataFrame({
            'age': age,
            'resting_blood_pressure': resting_bp,
            'cholesterol': cholesterol,
            'max_heart_rate': max_heart_rate,
            'oldpeak': oldpeak,
            'num_vessels': num_vessels,
            'thal': thal,
            'target': target
        })
        
        return data
    
    def generate_diver_user_data(self, n_samples=500):
        """
        Generate data for diver users with unique patterns:
        - Similar age to typical but different BP patterns
        - Different cholesterol patterns
        - Different heart rate recovery patterns
        """
        age = np.random.normal(45, 10, n_samples).clip(25, 70)
        resting_bp = np.random.normal(125, 18, n_samples).clip(90, 180)
        cholesterol = np.random.normal(230, 55, n_samples).clip(100, 380)
        max_heart_rate = np.random.normal(145, 22, n_samples).clip(100, 195)
        oldpeak = np.random.normal(1.2, 1.3, n_samples).clip(0, 4.5)
        num_vessels = np.random.choice([0, 1, 2, 3], n_samples, p=[0.55, 0.25, 0.15, 0.05])
        thal = np.random.choice([1, 2, 3], n_samples, p=[0.35, 0.45, 0.2])
        
        # Diver-specific risk patterns
        risk_score = (age * 0.018 + (resting_bp - 120) * 0.012 + 
                     (cholesterol - 200) * 0.0035 + oldpeak * 0.28 + 
                     num_vessels * 0.35 + (thal == 3) * 0.45)
        target = (risk_score + np.random.normal(0, 0.28, n_samples) > 0.48).astype(int)
        
        data = pd.DataFrame({
            'age': age,
            'resting_blood_pressure': resting_bp,
            'cholesterol': cholesterol,
            'max_heart_rate': max_heart_rate,
            'oldpeak': oldpeak,
            'num_vessels': num_vessels,
            'thal': thal,
            'target': target
        })
        
        return data
    
    def prepare_data_for_training(self, data, scale=True):
        """Prepare data by separating features and target"""
        # Exclude both 'target' and 'user_type' columns from features
        feature_cols = [col for col in data.columns if col not in ['target', 'user_type']]
        X = data[feature_cols].values
        y = data['target'].values
        
        if scale:
            X = self.scaler.fit_transform(X)
        
        return X, y, feature_cols
    
    def generate_all_user_types(self, n_samples_per_type=500):
        """Generate data for all three user types"""
        typical = self.generate_typical_user_data(n_samples_per_type)
        athletic = self.generate_athletic_user_data(n_samples_per_type)
        diver = self.generate_diver_user_data(n_samples_per_type)
        
        typical['user_type'] = 'typical'
        athletic['user_type'] = 'athletic'
        diver['user_type'] = 'diver'
        
        return {
            'typical': typical,
            'athletic': athletic,
            'diver': diver
        }
