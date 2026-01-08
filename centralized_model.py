"""
Centralized Model Module
Trains a centralized heart disease prediction model using all data
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


class CentralizedModel:
    """Centralized machine learning model for heart disease prediction"""
    
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=10,
            min_samples_split=5
        )
        self.is_trained = False
        self.accuracy = None
        self.scaler = None
    
    def train(self, X, y):
        """Train the centralized model on all data"""
        print("Training centralized model...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.is_trained = True
        
        print(f"Centralized Model Accuracy: {self.accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return self.accuracy, y_test, y_pred
    
    def predict(self, X):
        """Make predictions using the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def get_model_parameters(self):
        """Extract model parameters (for federated learning simulation)"""
        if not self.is_trained:
            raise ValueError("Model must be trained before extracting parameters")
        
        # Extract feature importances and tree structures
        # For simplicity, we'll use feature importances as model representation
        feature_importances = self.model.feature_importances_
        n_estimators = len(self.model.estimators_)
        
        return {
            'feature_importances': feature_importances,
            'n_estimators': n_estimators,
            'classes': self.model.classes_.tolist()
        }
    
    def save_model(self, filepath='models/centralized_model.pkl'):
        """Save the trained model to disk"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/centralized_model.pkl'):
        """Load a trained model from disk"""
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"Model loaded from {filepath}")
