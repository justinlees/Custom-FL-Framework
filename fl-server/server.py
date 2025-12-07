from concurrent import futures
import grpc
import numpy as np

import federated_pb2
import federated_pb2_grpc

from .components import ClientManager, ModelRepository, AggregationEngine, Orchestrator

class FederatedLearningServicer(federated_pb2_grpc.FederatedLearningServicer):
    def __init__(self, orchestrator, client_manager, model_repo):
        self.orchestrator = orchestrator
        self.client_manager = client_manager
        self.model_repo = model_repo

    def RegisterClient(self, request, context):
        self.client_manager.register_client(request.client_id)
        
        # Trigger round start check
        if not self.orchestrator.is_round_active:
             self.orchestrator.start_new_round_if_possible() # Calls start_new_round internally
             # Note: logic inside start_new_round handles the check
             # But here we explicitly check if we should trigger
             if self.client_manager.get_available_clients_count() >= self.orchestrator.CLIENTS_PER_ROUND:
                 self.orchestrator.start_new_round()

        # --- KEY CHANGE: Send the active config JSON to the client ---
        config_json_str = self.orchestrator.active_config_json
        
        return federated_pb2.ClientRegistrationResponse(
            message=f"Client {request.client_id} registered.",
            config_json=config_json_str # Send config
        )

    def GetLatestModel(self, request, context):
        round_number, weights = self.model_repo.get_global_model()
        partner_id, seed = self.orchestrator.get_pairing_info_for_client(request.client_id)
        
        status_str = self.orchestrator.training_status
        # Map string status to Enum
        if status_str == "COMPLETED":
            status_enum = federated_pb2.COMPLETED
        else:
            status_enum = federated_pb2.IN_PROGRESS
        
        return federated_pb2.GetLatestModelResponse(
            round_number=round_number, 
            weights=weights.tobytes(), 
            partner_id=partner_id, 
            shared_seed=seed,
            status=status_enum
        )

    def SubmitModelUpdate(self, request, context):
        update = np.frombuffer(request.weights, dtype=np.float32)
        self.orchestrator.receive_client_update(request.client_id, request.round_number, update)
        return federated_pb2.ModelUpdateResponse(message="Update received.")
    
    def SubmitEvaluationResult(self, request, context):
        self.orchestrator.receive_evaluation_result(request.client_id, request.round_number, request.loss, request.metric)
        return federated_pb2.ModelUpdateResponse(message="Evaluation received.")

def serve():
    # Instantiate components without config first (Orchestrator loads it)
    # Actually, ModelRepo and ClientMgr need simple init
    client_manager = ClientManager() 
    # ModelRepo needs to wait for config load inside Orchestrator or be passed later?
    # Better design: Create ModelRepo empty, let Orchestrator init it.
    model_repo = ModelRepository() 
    
    aggregator = AggregationEngine()
    
    # Orchestrator loads config and inits ModelRepo
    orchestrator = Orchestrator(client_manager, model_repo, aggregator, None) # Config loaded inside
    
    # We need to fix the dependency injection. 
    # Let's adjust Orchestrator to instantiate what it needs or load config first.
    # REVISION to serve():
    
    # 1. Instantiate components
    client_manager = ClientManager()
    model_repo = ModelRepository()
    aggregator = AggregationEngine()
    
    # 2. Orchestrator loads config on init and sets up the rest
    orchestrator = Orchestrator(client_manager, model_repo, aggregator)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    federated_pb2_grpc.add_FederatedLearningServicer_to_server(
        FederatedLearningServicer(orchestrator, client_manager, model_repo),
        server
    )
    server.add_insecure_port('[::]:50051')
    print("gRPC server started on port 50051 (Session Mode).")
    print("Press Ctrl+C to stop the server.")
    server.start()
    server.wait_for_termination()

if __name__ == "__main__":
    serve()