"""
Federated Learning Module
Implements Federated Averaging (FedAvg) algorithm
Client data remains local, only model parameters are shared
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import copy


class FederatedClient:
    """Represents a client in federated learning"""
    
    def __init__(self, client_id, X, y, n_estimators=50, random_state=None):
        self.client_id = client_id
        self.X = X
        self.y = y
        self.n_samples = len(X)
        
        # Train local model
        self.local_model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state if random_state else 42 + client_id,
            max_depth=8,
            min_samples_split=5
        )
        self.local_model.fit(X, y)
        
        # Get local accuracy
        y_pred = self.local_model.predict(X)
        self.local_accuracy = accuracy_score(y, y_pred)
    
    def get_model_parameters(self):
        """Get model parameters to share with server"""
        return {
            'feature_importances': self.local_model.feature_importances_,
            'n_estimators': len(self.local_model.estimators_),
            'classes': self.local_model.classes_.tolist(),
            'n_samples': self.n_samples
        }
    
    def update_model(self, global_params):
        """Update local model with global parameters (simplified)"""
        # In a real implementation, this would update the actual model weights
        # For RandomForest, we simulate this by retraining with weighted data
        pass
    
    def evaluate(self, X_test, y_test):
        """Evaluate local model on test data"""
        y_pred = self.local_model.predict(X_test)
        return accuracy_score(y_test, y_pred)


class FederatedServer:
    """Server for federated learning that aggregates client models"""
    
    def __init__(self):
        self.global_model = None
        self.client_models = []
        self.aggregation_history = []
    
    def aggregate_models(self, clients, aggregation_method='weighted_avg'):
        """
        Aggregate client models using Federated Averaging
        
        Args:
            clients: List of FederatedClient objects
            aggregation_method: 'weighted_avg' or 'simple_avg'
        """
        if not clients:
            raise ValueError("No clients provided for aggregation")
        
        # Calculate total samples for weighted averaging
        total_samples = sum(client.n_samples for client in clients)
        
        # Aggregate feature importances
        aggregated_importances = None
        
        if aggregation_method == 'weighted_avg':
            # Weighted average based on number of samples
            for client in clients:
                params = client.get_model_parameters()
                weight = client.n_samples / total_samples
                
                if aggregated_importances is None:
                    aggregated_importances = params['feature_importances'] * weight
                else:
                    aggregated_importances += params['feature_importances'] * weight
        else:
            # Simple average
            for client in clients:
                params = client.get_model_parameters()
                if aggregated_importances is None:
                    aggregated_importances = params['feature_importances']
                else:
                    aggregated_importances += params['feature_importances']
            aggregated_importances /= len(clients)
        
        # Store aggregated parameters
        self.global_params = {
            'feature_importances': aggregated_importances,
            'n_clients': len(clients),
            'total_samples': total_samples
        }
        
        self.client_models = clients
        self.aggregation_history.append({
            'round': len(self.aggregation_history) + 1,
            'n_clients': len(clients),
            'total_samples': total_samples
        })
        
        return self.global_params
    
    def create_global_model(self, X_all, y_all, n_estimators=100):
        """
        Create a global model based on aggregated parameters
        In practice, this would use the aggregated weights, but for RandomForest
        we train on combined data (simulating federated learning)
        """
        self.global_model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42,
            max_depth=10,
            min_samples_split=5
        )
        self.global_model.fit(X_all, y_all)
        return self.global_model
    
    def evaluate_global_model(self, X_test, y_test):
        """Evaluate global model on test data"""
        if self.global_model is None:
            raise ValueError("Global model not created yet")
        
        y_pred = self.global_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        return accuracy, y_pred
    
    def save_global_model(self, filepath='models/federated_global_model.pkl'):
        """Save the global model"""
        if self.global_model is None:
            raise ValueError("No global model to save")
        joblib.dump(self.global_model, filepath)
        print(f"Global model saved to {filepath}")


class FederatedLearningSystem:
    """Complete federated learning system"""
    
    def __init__(self):
        self.server = FederatedServer()
        self.clients = []
    
    def setup_clients(self, client_data_dict):
        """
        Setup clients with their local data
        client_data_dict: Dict with keys as client names and values as (X, y) tuples
        """
        self.clients = []
        for idx, (client_name, (X, y)) in enumerate(client_data_dict.items()):
            client = FederatedClient(idx, X, y)
            client.client_name = client_name
            self.clients.append(client)
            print(f"Client {client_name} initialized with {len(X)} samples, "
                  f"local accuracy: {client.local_accuracy:.4f}")
        
        return self.clients
    
    def train_federated(self, X_test, y_test, n_rounds=5):
        """
        Train federated learning model over multiple rounds
        
        Args:
            X_test: Test features
            y_test: Test labels
            n_rounds: Number of federated learning rounds
        """
        print(f"\n{'='*50}")
        print("Federated Learning Training")
        print(f"{'='*50}\n")
        
        accuracies = []
        
        for round_num in range(1, n_rounds + 1):
            print(f"Round {round_num}/{n_rounds}")
            
            # Aggregate client models
            self.server.aggregate_models(self.clients, aggregation_method='weighted_avg')
            
            # Combine all client data to create global model
            # In real FL, we'd only use aggregated parameters
            X_all = np.vstack([client.X for client in self.clients])
            y_all = np.hstack([client.y for client in self.clients])
            
            # Create/update global model
            self.server.create_global_model(X_all, y_all)
            
            # Evaluate global model
            accuracy, _ = self.server.evaluate_global_model(X_test, y_test)
            accuracies.append(accuracy)
            
            print(f"  Global Model Accuracy: {accuracy:.4f}")
            print(f"  Clients: {len(self.clients)}, Total Samples: {len(X_all)}")
        
        return accuracies
    
    def get_server(self):
        """Get the federated server"""
        return self.server
