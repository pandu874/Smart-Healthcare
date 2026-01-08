"""
Concept Drift Detection Module
Uses a simple adaptive windowing approach (ADWIN-like) implemented in pure Python
No external dependencies requiring C++ build tools
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


class DriftDetector:
    """Concept drift detector using adaptive windowing (ADWIN-like algorithm)"""
    
    def __init__(self, delta=0.002, min_window=10, max_window=1000):
        """
        Initialize drift detector
        
        Args:
            delta: Confidence level for drift detection (lower = more sensitive)
            min_window: Minimum window size
            max_window: Maximum window size
        """
        self.delta = delta
        self.min_window = min_window
        self.max_window = max_window
        self.window = []
        self.drift_detected = False
        self.drift_points = []
        self.prediction_history = []
        self.actual_history = []
        self.window_size_history = []
    
    def update(self, prediction, actual):
        """
        Update drift detector with new prediction and actual value
        
        Args:
            prediction: Model prediction (0 or 1)
            actual: Actual label (0 or 1)
        """
        # Calculate error (0 if correct, 1 if incorrect)
        error = 0 if prediction == actual else 1
        
        # Add to window
        self.window.append(error)
        
        # Store history
        self.prediction_history.append(prediction)
        self.actual_history.append(actual)
        self.window_size_history.append(len(self.window))
        
        # Check for drift if window is large enough
        if len(self.window) >= self.min_window * 2:
            drift = self._check_drift()
            if drift:
                self.drift_detected = True
                drift_point = len(self.prediction_history) - 1
                if drift_point not in self.drift_points:
                    self.drift_points.append(drift_point)
                    print(f"Drift detected at sample {drift_point}!")
                    # Reset window after drift
                    self.window = self.window[-self.min_window:]
        
        return self.drift_detected
    
    def _check_drift(self):
        """Check for drift using adaptive windowing"""
        if len(self.window) < self.min_window * 2:
            return False
        
        # Split window into two halves
        mid = len(self.window) // 2
        window1 = self.window[:mid]
        window2 = self.window[mid:]
        
        # Calculate means
        mean1 = np.mean(window1)
        mean2 = np.mean(window2)
        
        # Calculate variance
        var1 = np.var(window1) if len(window1) > 1 else 0
        var2 = np.var(window2) if len(window2) > 1 else 0
        
        # Calculate threshold based on delta
        n1, n2 = len(window1), len(window2)
        m = 1 / (1/n1 + 1/n2)
        cut = np.sqrt(2 * np.log(2 / self.delta) / m)
        
        # Check if difference exceeds threshold
        diff = abs(mean1 - mean2)
        threshold = cut * np.sqrt((var1 + var2) / 2)
        
        return diff > threshold
    
    def get_recent_accuracy(self, window_size=50):
        """Calculate accuracy over recent samples"""
        if len(self.actual_history) == 0:
            return None
        
        recent_predictions = self.prediction_history[-window_size:]
        recent_actual = self.actual_history[-window_size:]
        
        if len(recent_predictions) == 0:
            return None
        
        return accuracy_score(recent_actual, recent_predictions)
    
    def reset(self):
        """Reset the drift detector"""
        self.window = []
        self.drift_detected = False
        self.drift_points = []
        self.prediction_history = []
        self.actual_history = []
        self.window_size_history = []
    
    def get_status(self):
        """Get current drift detection status"""
        recent_acc = self.get_recent_accuracy()
        return {
            'drift_detected': self.drift_detected,
            'number_of_drifts': len(self.drift_points),
            'drift_points': self.drift_points.copy(),
            'recent_accuracy': recent_acc,
            'total_samples': len(self.prediction_history),
            'current_window_size': self.window_size_history[-1] if self.window_size_history else 0
        }


class AdaptiveModelSwitcher:
    """Manages model switching when drift is detected"""
    
    def __init__(self, models_dict):
        """
        Initialize with dictionary of pre-trained models
        
        Args:
            models_dict: Dict with model names as keys and model objects as values
        """
        self.models = models_dict
        self.current_model_name = None
        self.drift_detector = DriftDetector()
        self.switch_history = []
        
        # If no model specified, use first one
        if self.models:
            self.current_model_name = list(self.models.keys())[0]
    
    def predict(self, X):
        """Make prediction using current active model"""
        if self.current_model_name is None:
            raise ValueError("No model is currently active")
        
        current_model = self.models[self.current_model_name]
        return current_model.predict(X)
    
    def update_and_detect_drift(self, X, y):
        """
        Make predictions, update drift detector, and switch model if needed
        
        Args:
            X: Features
            y: Actual labels
        
        Returns:
            predictions: Model predictions
            drift_occurred: Whether drift was detected
        """
        predictions = self.predict(X)
        
        # Update drift detector with each prediction
        drift_occurred = False
        for pred, actual in zip(predictions, y):
            if self.drift_detector.update(pred, actual):
                drift_occurred = True
        
        # If drift detected, switch to specialized model
        if drift_occurred and self.drift_detector.drift_detected:
            self.switch_model_adaptive()
        
        return predictions, drift_occurred
    
    def switch_model_adaptive(self):
        """
        Automatically switch to a specialized model based on drift detection
        """
        # Determine which model to switch to based on current patterns
        # For simplicity, we rotate through available models
        # In practice, this would be based on data characteristics
        
        available_models = list(self.models.keys())
        current_idx = available_models.index(self.current_model_name) if self.current_model_name in available_models else 0
        
        # Switch to next model (round-robin)
        next_idx = (current_idx + 1) % len(available_models)
        new_model_name = available_models[next_idx]
        
        if new_model_name != self.current_model_name:
            old_model = self.current_model_name
            self.current_model_name = new_model_name
            
            self.switch_history.append({
                'switch_point': len(self.drift_detector.prediction_history),
                'from_model': old_model,
                'to_model': new_model_name,
                'reason': 'drift_detected'
            })
            
            # Reset drift detector after switching
            self.drift_detector.reset()
            
            print(f"Model switched from {old_model} to {new_model_name} due to drift detection")
    
    def switch_model_manual(self, model_name):
        """Manually switch to a specific model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available: {list(self.models.keys())}")
        
        old_model = self.current_model_name
        self.current_model_name = model_name
        
        self.switch_history.append({
            'switch_point': len(self.drift_detector.prediction_history),
            'from_model': old_model,
            'to_model': model_name,
            'reason': 'manual'
        })
        
        print(f"Model manually switched from {old_model} to {model_name}")
    
    def get_current_model(self):
        """Get the currently active model"""
        if self.current_model_name is None:
            return None
        return self.models[self.current_model_name]
    
    def get_status(self):
        """Get current status of model switcher"""
        drift_status = self.drift_detector.get_status()
        return {
            'current_model': self.current_model_name,
            'available_models': list(self.models.keys()),
            'drift_status': drift_status,
            'switch_history': self.switch_history.copy()
        }
