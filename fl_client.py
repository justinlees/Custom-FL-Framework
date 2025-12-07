import numpy as np
import time
import argparse
import json
import grpc
from collections import OrderedDict
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import transforms
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager

import federated_pb2
import federated_pb2_grpc

# Default address (can override)
SERVER_ADDRESS = 'localhost:50051' 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Net(nn.Module):
    def __init__(self, num_classes):
        super(Net, self).__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.layer2 = nn.Sequential(nn.Conv2d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.fc = nn.Linear(7 * 7 * 32, num_classes)
    def forward(self, x):
        out = self.layer1(x); out = self.layer2(out)
        out = out.reshape(out.size(0), -1); out = self.fc(out)
        return out

class FLClient:
    def __init__(self, client_id: str, data_path: str):
        self.client_id = client_id
        self.data_path = data_path
        self.current_round = -1
        
        # We don't load config here anymore!
        self.config = None 
        
        self.channel = grpc.insecure_channel(SERVER_ADDRESS)
        self.stub = federated_pb2_grpc.FederatedLearningStub(self.channel)
        
        self.model = None
        self.optimizer = None
        self.privacy_engine = None
        self.history = {'rounds': [], 'loss': [], 'acc': []}

    def configure(self, config_json_str):
        """Initializes model and params based on config received from server."""
        print("Received configuration from server.")
        self.config = json.loads(config_json_str)
        
        # Extract params
        self.local_epochs = self.config['training_params']['local_epochs']
        self.learning_rate = self.config['training_params']['learning_rate']
        self.batch_size = self.config['training_params']['batch_size']
        
        self.target_delta = self.config['privacy_params']['target_delta']
        self.target_epsilon = self.config['privacy_params']['target_epsilon']
        self.max_grad_norm = self.config['privacy_params']['max_grad_norm']
        
        # Init Model
        num_classes = self.config['model_architecture']['num_classes']
        self.model = Net(num_classes).to(DEVICE)
        
        # Init Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Init Opacus
        self.privacy_engine = PrivacyEngine()
        
        # Load Data (Generic)
        self.train_loader, self.test_loader = self.load_data()
        print(f"Client configured. Device: {DEVICE}")

    def load_data(self):
        # Generic loader from previous version
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[.5], std=[.5])])
        data = np.load(self.data_path)
        train_img, train_lbl = data['train_images'], data['train_labels']
        test_img, test_lbl = data['test_images'], data['test_labels']
        
        # Convert to tensor
        tr_x = torch.stack([transform(img) for img in train_img])
        tr_y = torch.tensor(train_lbl, dtype=torch.long).squeeze()
        te_x = torch.stack([transform(img) for img in test_img])
        te_y = torch.tensor(test_lbl, dtype=torch.long).squeeze()
        
        tr_ds = TensorDataset(tr_x, tr_y)
        te_ds = TensorDataset(te_x, te_y)
        
        tr_loader = DataLoader(tr_ds, batch_size=self.batch_size, shuffle=True, drop_last=True)
        te_loader = DataLoader(te_ds, batch_size=self.batch_size, shuffle=False)
        return tr_loader, te_loader

    # ... (get_weights, set_weights, evaluate, train, submit_model_update, submit_evaluation_result SAME AS BEFORE)
    # I am omitting them here for brevity, but they are IDENTICAL to the last verified code.
    # COPY THEM FROM PREVIOUS RESPONSE.
    
    # ... PASTE METHODS HERE ...
    def get_weights(self):
        return np.concatenate([p.data.cpu().numpy().flatten() for p in self.model.parameters()])
    
    def set_weights(self, weights: np.ndarray):
        state_dict = OrderedDict()
        start = 0
        self.model.to(DEVICE)
        for name, param in self.model.named_parameters():
            end = start + param.numel()
            state_dict[name] = torch.from_numpy(weights[start:end].reshape(param.shape)).to(DEVICE)
            start = end
        self.model.load_state_dict(state_dict)

    def evaluate(self):
        self.model.eval()
        correct, total, loss_sum = 0, 0, 0.0
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss_sum += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0
        avg_loss = loss_sum / len(self.test_loader) if len(self.test_loader) > 0 else 0
        return avg_loss, accuracy

    def train(self):
        print(f"Training {self.local_epochs} epochs...")
        self.model.train()
        if hasattr(self.privacy_engine, 'steps'): self.privacy_engine.detach()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        model, optimizer, train_loader = self.privacy_engine.make_private_with_epsilon(
            module=self.model, optimizer=self.optimizer, data_loader=self.train_loader,
            epochs=self.local_epochs, target_epsilon=self.target_epsilon,
            target_delta=self.target_delta, max_grad_norm=self.max_grad_norm,
        )
        self.model = model
        self.optimizer = optimizer
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(self.local_epochs):
            with BatchMemoryManager(data_loader=train_loader, max_physical_batch_size=self.batch_size, optimizer=self.optimizer) as loader:
                for img, lbl in loader:
                    img, lbl = img.to(DEVICE), lbl.to(DEVICE)
                    self.optimizer.zero_grad()
                    loss = criterion(self.model(img), lbl)
                    loss.backward()
                    self.optimizer.step()
        print("Training complete.")

    def submit_model_update(self, update):
        # SecAgg Logic (Same as before)
        final_update = update
        if self.round_info["partner_id"]:
            print(f"SecAgg masking with {self.round_info['partner_id']}")
            rng = np.random.RandomState(self.round_info["shared_seed"])
            mask = rng.randn(len(update)).astype(np.float32)
            if self.client_id < self.round_info["partner_id"]: final_update += mask
            else: final_update -= mask
        
        try:
            req = federated_pb2.ModelUpdateRequest(client_id=self.client_id, round_number=self.current_round, weights=final_update.tobytes())
            self.stub.SubmitModelUpdate(req)
        except grpc.RpcError as e: print(f"Submit error: {e}")

    def submit_evaluation_result(self, loss, metric):
        try:
            req = federated_pb2.EvaluationResult(client_id=self.client_id, round_number=self.current_round, loss=loss, metric=metric)
            self.stub.SubmitEvaluationResult(req)
        except grpc.RpcError: pass

    def plot_results(self):
        # Plotting logic (Same as before)
        if not self.history['rounds']: return
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1); plt.plot(self.history['rounds'], self.history['acc']); plt.title('Acc')
        plt.subplot(1, 2, 2); plt.plot(self.history['rounds'], self.history['loss']); plt.title('Loss'); plt.yscale('log')
        plt.savefig(f'client_{self.client_id}_results.png'); plt.close()

    def register_with_server(self):
        # Modified to get config
        try:
            req = federated_pb2.ClientRegistrationRequest(client_id=self.client_id)
            res = self.stub.RegisterClient(req)
            print(f"Registered. Server msg: {res.message}")
            # --- KEY CHANGE: Configure client with received JSON ---
            self.configure(res.config_json)
            return True
        except grpc.RpcError as e:
            print(f"Registration failed: {e}")
            return False

    def fetch_latest_model(self):
        # (Same logic, check COMPLETED)
        try:
            req = federated_pb2.GetLatestModelRequest(client_id=self.client_id)
            res = self.stub.GetLatestModel(req)
            if res.status == federated_pb2.COMPLETED:
                print("Session Complete.")
                final_weights = np.frombuffer(res.weights, dtype=np.float32).copy()
                self.set_weights(final_weights)
                np.save(f"final_model_{self.client_id}.npy", final_weights)
                self.plot_results()
                return "TRAINING_COMPLETE"
            
            if res.round_number > self.current_round:
                self.current_round = res.round_number
                w = np.frombuffer(res.weights, dtype=np.float32).copy()
                self.set_weights(w)
                self.round_info = {"initial_weights": w, "partner_id": res.partner_id, "shared_seed": res.shared_seed}
                return True
            return False
        except grpc.RpcError: return False

    def run(self):
        # Polling loop for registration
        while True:
            if self.register_with_server():
                break
            print("Server not available or training in progress. Retrying in 5s...")
            time.sleep(5)
        
        while True:
            status = self.fetch_latest_model()
            if status == "TRAINING_COMPLETE":
                print("Client finished. Resetting state for new session...")
                # Optional: break to exit, or reset internal state to wait for next session
                break 
            
            if status == True:
                l, a = self.evaluate()
                print(f"Round {self.current_round} | Loss: {l:.4f} | Acc: {a:.4f}")
                self.submit_evaluation_result(l, a)
                self.history['rounds'].append(self.current_round)
                self.history['loss'].append(l)
                self.history['acc'].append(a)
                
                iw = self.round_info["initial_weights"]
                self.train()
                up = self.get_weights() - iw
                self.submit_model_update(up)
            
            time.sleep(5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", required=True)
    parser.add_argument("--data-path", required=True)
    args = parser.parse_args()
    FLClient(args.client_id, args.data_path).run()