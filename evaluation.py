"""
Evaluation Module
Compares centralized vs federated learning and generates visualization graphs
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class ModelEvaluator:
    """Evaluates and compares different models"""
    
    def __init__(self):
        self.evaluation_results = {}
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluate a model and store results
        
        Args:
            model: Trained model with predict method
            X_test: Test features
            y_test: Test labels
            model_name: Name for the model
        """
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        self.evaluation_results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'actual': y_test,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return self.evaluation_results[model_name]
    
    def compare_models(self, model_names=None):
        """
        Compare multiple models
        
        Args:
            model_names: List of model names to compare. If None, compares all.
        """
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        comparison = {}
        for name in model_names:
            if name in self.evaluation_results:
                comparison[name] = {
                    'accuracy': self.evaluation_results[name]['accuracy'],
                    'precision': self.evaluation_results[name]['precision'],
                    'recall': self.evaluation_results[name]['recall'],
                    'f1_score': self.evaluation_results[name]['f1_score']
                }
        
        return comparison
    
    def plot_comparison(self, save_path='static/comparison_graph.png'):
        """
        Create comparison visualization of all evaluated models
        """
        if not self.evaluation_results:
            print("No evaluation results to plot")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Comparison: Centralized vs Federated Learning', fontsize=16, fontweight='bold')
        
        model_names = list(self.evaluation_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        # Bar plot for each metric
        for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[idx // 2, idx % 2]
            values = [self.evaluation_results[name][metric] for name in model_names]
            
            bars = ax.bar(model_names, values, alpha=0.7, color=['#3498db', '#e74c3c', '#2ecc71'][:len(model_names)])
            ax.set_ylabel(label, fontsize=12)
            ax.set_title(f'{label} Comparison', fontsize=13, fontweight='bold')
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Comparison graph saved to {save_path}")
        return save_path
    
    def plot_confusion_matrices(self, save_path='static/confusion_matrices.png'):
        """Plot confusion matrices for all models"""
        if not self.evaluation_results:
            print("No evaluation results to plot")
            return None
        
        n_models = len(self.evaluation_results)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        fig.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold')
        
        for idx, (model_name, results) in enumerate(self.evaluation_results.items()):
            cm = results['confusion_matrix']
            im = axes[idx].imshow(cm, interpolation='nearest', cmap='Blues')
            axes[idx].figure.colorbar(im, ax=axes[idx])
            
            # Add text annotations
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    axes[idx].text(j, i, format(cm[i, j], 'd'),
                                 ha="center", va="center",
                                 color="white" if cm[i, j] > thresh else "black")
            
            axes[idx].set(xticks=np.arange(cm.shape[1]),
                         yticks=np.arange(cm.shape[0]),
                         xticklabels=['No Disease', 'Disease'],
                         yticklabels=['No Disease', 'Disease'],
                         title=f'{model_name}',
                         ylabel='Actual',
                         xlabel='Predicted')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrices saved to {save_path}")
        return save_path
    
    def plot_federated_learning_progress(self, accuracies, save_path='static/federated_progress.png'):
        """Plot federated learning accuracy over rounds"""
        if accuracies is None or len(accuracies) == 0:
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'Federated learning data not available yet.', 
                    ha='center', va='center', fontsize=14, transform=plt.gca().transAxes)
            plt.title('Federated Learning Progress Over Rounds', fontsize=14, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(accuracies) + 1), accuracies, marker='o', linewidth=2, markersize=8)
        plt.xlabel('Federated Learning Round', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Federated Learning Progress Over Rounds', fontsize=14, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.ylim(0, 1)
        
        # Add value labels
        for i, acc in enumerate(accuracies):
            plt.text(i + 1, acc + 0.02, f'{acc:.3f}', ha='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Federated learning progress graph saved to {save_path}")
        return save_path
    
    def plot_drift_detection(self, drift_detector, save_path='static/drift_detection.png'):
        """Plot drift detection history"""
        if drift_detector is None or not drift_detector.prediction_history:
            print("No drift detection history to plot")
            # Create a placeholder plot
            plt.figure(figsize=(12, 8))
            plt.text(0.5, 0.5, 'No drift detection data available yet.\nUpload data with target labels to enable drift detection.', 
                    ha='center', va='center', fontsize=14, transform=plt.gca().transAxes)
            plt.title('Concept Drift Detection Using ADWIN', fontsize=16, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        
        # Calculate rolling accuracy
        window_size = 50
        rolling_acc = []
        for i in range(len(drift_detector.prediction_history)):
            if i < window_size:
                window_predictions = drift_detector.prediction_history[:i+1]
                window_actual = drift_detector.actual_history[:i+1]
            else:
                window_predictions = drift_detector.prediction_history[i-window_size+1:i+1]
                window_actual = drift_detector.actual_history[i-window_size+1:i+1]
            
            acc = accuracy_score(window_actual, window_predictions)
            rolling_acc.append(acc)
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        fig.suptitle('Concept Drift Detection Using ADWIN', fontsize=16, fontweight='bold')
        
        # Plot rolling accuracy
        axes[0].plot(rolling_acc, linewidth=2, color='#3498db')
        axes[0].axhline(y=np.mean(rolling_acc), color='r', linestyle='--', label='Mean Accuracy')
        axes[0].set_ylabel('Rolling Accuracy (50 samples)', fontsize=12)
        axes[0].set_title('Model Performance Over Time', fontsize=13, fontweight='bold')
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        axes[0].set_ylim(0, 1)
        
        # Mark drift points
        for drift_point in drift_detector.drift_points:
            if drift_point < len(rolling_acc):
                axes[0].axvline(x=drift_point, color='red', linestyle='--', alpha=0.7, linewidth=2)
                axes[0].text(drift_point, 0.9, f'Drift\nDetected', ha='center', fontsize=9, 
                           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        # Plot window size
        if drift_detector.window_size_history:
            axes[1].plot(drift_detector.window_size_history, linewidth=2, color='#e74c3c')
            axes[1].set_ylabel('ADWIN Window Size', fontsize=12)
            axes[1].set_xlabel('Sample Number', fontsize=12)
            axes[1].set_title('ADWIN Adaptive Window Size', fontsize=13, fontweight='bold')
            axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Drift detection graph saved to {save_path}")
        return save_path
    
    def generate_all_plots(self, federated_accuracies=None, drift_detector=None):
        """Generate all evaluation plots"""
        plots = {}
        
        # Create static directory if it doesn't exist
        import os
        os.makedirs('static', exist_ok=True)
        
        if self.evaluation_results:
            plots['comparison'] = self.plot_comparison()
            plots['confusion_matrices'] = self.plot_confusion_matrices()
        
        if federated_accuracies:
            plots['federated_progress'] = self.plot_federated_learning_progress(federated_accuracies)
        
        if drift_detector:
            plots['drift_detection'] = self.plot_drift_detection(drift_detector)
        
        return plots
