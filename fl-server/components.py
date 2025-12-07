import numpy as np
import random
from typing import List, Dict, Tuple
import json
import time
import matplotlib.pyplot as plt

class ClientManager:
    def __init__(self):
        self.clients = {}
        self.selected_clients_for_round: List[str] = []

    def register_client(self, client_id: str):
        self.clients[client_id] = "available"
        print(f"Client {client_id} registered.")

    def get_available_clients_count(self) -> int:
        return len([s for s in self.clients.values() if s == 'available'])

    def select_clients(self, count_needed) -> List[str]:
        available = [cid for cid, s in self.clients.items() if s == 'available']
        if len(available) < count_needed: return []
        count = min(count_needed, len(available))
        if count % 2 != 0 and count > 1: count -= 1
        
        self.selected_clients_for_round = random.sample(available, count)
        for cid in self.selected_clients_for_round: self.clients[cid] = "busy"
        return self.selected_clients_for_round
    
    def make_clients_available(self):
        for cid in self.selected_clients_for_round:
            if cid in self.clients: self.clients[cid] = "available"
        self.selected_clients_for_round = []

    def reset(self):
        self.clients.clear()
        self.selected_clients_for_round.clear()

class ModelRepository:
    def __init__(self):
        self.global_model_weights = None
        self.current_round = 0

    def initialize_model(self, model_size):
        self.global_model_weights = np.random.randn(model_size).astype(np.float32)
        self.current_round = 0
        print(f"ModelRepository initialized. Size: {model_size}")

    def get_global_model(self) -> Tuple[int, np.ndarray]:
        return self.current_round, self.global_model_weights

    def update_global_model(self, new_weights: np.ndarray):
        self.global_model_weights = new_weights
        self.current_round += 1

class AggregationEngine:
    def aggregate_updates(self, current_weights: np.ndarray, updates: List[np.ndarray]) -> np.ndarray:
        if not updates: return current_weights
        print(f"Aggregating {len(updates)} updates...")
        return current_weights + np.mean(updates, axis=0)

class Orchestrator:
    def __init__(self, client_manager, model_repo, aggregator):
        self.client_manager = client_manager
        self.model_repo = model_repo
        self.aggregator = aggregator
        self.training_status = "IDLE"
        self.round_updates = {}
        self.round_evaluations = {}
        self.round_metrics = {}
        self.round_pairings = {}
        self.round_start_time = None
        self.is_round_active = False
        self.history = {'rounds': [], 'global_loss': [], 'global_acc': []}
        
        # Load config immediately
        self.reload_config()

    def reload_config(self):
        try:
            with open('config.json', 'r') as f:
                self.config = json.load(f)
                self.active_config_json = json.dumps(self.config)
            self.TOTAL_ROUNDS = self.config['total_rounds']
            self.CLIENTS_PER_ROUND = self.config['clients_per_round']
            self.model_repo.initialize_model(self.config['model_architecture']['total_weights_count'])
            print(f"Config loaded. Rounds: {self.TOTAL_ROUNDS}, Clients: {self.CLIENTS_PER_ROUND}")
        except Exception as e:
            print(f"Error loading config: {e}")

    def reset_experiment(self):
        print("\n--- RESETTING SERVER FOR NEW SESSION ---\n")
        self.client_manager.reset()
        self.round_updates.clear()
        self.round_evaluations.clear()
        self.round_metrics.clear()
        self.round_pairings.clear()
        self.history = {'rounds': [], 'global_loss': [], 'global_acc': []}
        self.is_round_active = False
        self.training_status = "IDLE"
        self.reload_config()

    def start_new_round(self):
        if self.training_status == "COMPLETED": return

        selected = self.client_manager.select_clients(self.CLIENTS_PER_ROUND)
        if not selected: return

        self.training_status = "IN_PROGRESS"
        self.is_round_active = True
        self.round_pairings.clear()
        
        # SecAgg pairing logic
        shuffled = random.sample(selected, len(selected))
        for i in range(0, len(shuffled), 2):
            if i + 1 < len(shuffled):
                c1, c2 = shuffled[i], shuffled[i+1]
                seed = random.randint(0, 2**32 - 1)
                self.round_pairings[c1] = (c2, seed)
                self.round_pairings[c2] = (c1, seed)
        
        r, _ = self.model_repo.get_global_model()
        print(f"\n=== Starting Round {r} ===")
        print(f"Clients: {selected}")
        self.round_start_time = time.time()

    def get_pairing_info_for_client(self, client_id):
        return self.round_pairings.get(client_id, ("", 0))

    def receive_client_update(self, client_id, round_number, update):
        if round_number != self.model_repo.current_round: return
        self.round_updates.setdefault(round_number, []).append(update)
        print(f"Received update: {client_id}")
        if len(self.round_updates[round_number]) >= len(self.client_manager.selected_clients_for_round):
            self.end_round()

    def receive_evaluation_result(self, client_id, round_number, loss, metric):
        self.round_evaluations.setdefault(round_number, []).append(loss)
        self.round_metrics.setdefault(round_number, []).append(metric)
        print(f"Eval {client_id}: Loss={loss:.4f}, Acc={metric:.4f}")

    def plot_results(self):
        if not self.history['rounds']: return
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(self.history['rounds'], self.history['global_acc'], label='Acc')
        plt.title('Accuracy')
        plt.subplot(1, 2, 2)
        plt.plot(self.history['rounds'], self.history['global_loss'], label='Loss')
        plt.title('Loss')
        plt.savefig('server_results.png')
        plt.close()

    def end_round(self):
        r, w = self.model_repo.get_global_model()
        duration = time.time() - self.round_start_time
        print(f"--- Round {r} Done ---")
        
        if self.round_evaluations.get(r):
            avg_loss = np.mean(self.round_evaluations[r])
            avg_acc = np.mean(self.round_metrics[r])
            print(f"Avg Loss: {avg_loss:.4f} | Avg Acc: {avg_acc:.4f}")
            self.history['rounds'].append(r)
            self.history['global_loss'].append(avg_loss)
            self.history['global_acc'].append(avg_acc)

        new_weights = self.aggregator.aggregate_updates(w, self.round_updates.get(r, []))
        self.model_repo.update_global_model(new_weights)
        print(f"Duration: {duration:.2f}s")
        
        self.is_round_active = False
        self.client_manager.make_clients_available()
        
        if self.model_repo.current_round >= self.TOTAL_ROUNDS:
            print("\n=== SESSION COMPLETE ===")
            np.save("final_global_model.npy", self.model_repo.global_model_weights)
            self.plot_results()
            self.training_status = "COMPLETED"
            # Auto-reset logic
            self.reset_experiment()
        else:
            self.start_new_round()