import torch
from typing import List

def partitioning(W: List[torch.Tensor], LK: int) -> List[List[torch.Tensor]]:
    """
    Partition the global model weights into LK basic sub-structure models,
    aligning both output and input features across layers.
    """
    basic_sub_models = [[] for _ in range(LK)] 
    
    prev_out_indices = None  # will store previous layer slices

    for layer_idx, layer_weights in enumerate(W):
        if layer_weights.ndim == 2:  # ---- Case: weight matrix ----
            n_out, n_in = layer_weights.shape
            slice_out_size = n_out // LK
            layer_slices_out = []  # store out indices for this layer

            for k in range(LK):
                # Output neuron indices
                out_start = k * slice_out_size
                out_end = (k + 1) * slice_out_size if k < LK - 1 else n_out
                out_indices = list(range(out_start, out_end))
                layer_slices_out.append(out_indices)

                # Input neuron indices
                if layer_idx == 0:
                    in_indices = list(range(n_in))  # first layer uses all input features
                else:
                    in_indices = prev_out_indices[k]  # align with previous layer slice

                sub_weights = layer_weights[out_indices, :][:, in_indices]
                basic_sub_models[k].append(sub_weights)

            # Update prev_out_indices for next layer
            prev_out_indices = layer_slices_out

        elif layer_weights.ndim == 1:  # ---- Case: bias vector ----
            n_out = layer_weights.shape[0]
            slice_out_size = n_out // LK

            for k in range(LK):
                out_start = k * slice_out_size
                out_end = (k + 1) * slice_out_size if k < LK - 1 else n_out
                out_indices = list(range(out_start, out_end))

                sub_bias = layer_weights[out_indices]
                basic_sub_models[k].append(sub_bias)

        else:
            raise ValueError(f"Unsupported tensor shape {layer_weights.shape}")

    return basic_sub_models

import torch

import torch

import torch
from typing import Dict, List

def assign_substructures_to_clients(
    basic_substructures: List[List[torch.Tensor]],
    clients_list: List[tuple]  ,
    id_cluster: int # chaque tuple = (client, budget)
) -> List[dict]:
    """
    Assign basic sub-structures to satellites based on their budgets.

    Args:
        basic_substructures (list of list of torch.Tensor): [S1, S2, ..., SN], each Si is a list of layer tensors
        clients_list (list of tuple): [(client_id, budget), ...]

    Returns:
        list of dict: each dict contains {"cid", "tensor_conc", "instruct"}
    """
    N = len(basic_substructures)
    assignments = []

    for client, budget in clients_list:
        #client_id = client.cid if hasattr(client, "cid") else str(client)

        # Combien de slices le client peut gérer
        num_slices = int(round(budget * N))
        num_slices = max(1, min(num_slices, N))

        # Sélectionner les premières sous-structures
        selected_indices = list(range(num_slices))
        selected_tensors = [basic_substructures[i] for i in selected_indices]

        # On envoie la liste des sous-structures sans concaténer
        assigned_tensor = selected_tensors

        instructions = {
            "indices": selected_indices,
            "budget": budget,
            "lk": N,
            "cluster" : id_cluster
        }

        assignments.append({
            "cid": client,
            "tensor_conc": assigned_tensor,
            "instruct": instructions
            
        })

    return assignments



'''def assign_substructures_to_clients(basic_substructures, cluster,id_cluster):
    """
    Assign basic sub-structures to satellites in a cluster based on their budgets.

    Args:
        basic_substructures (list of torch.Tensor): List of basic sub-structure models [S1, S2, ..., SN].
        cluster (list of dict): Each element is {"id": int, "budget": float} for a satellite.

    Returns:
        list of tuples: Each tuple is (client_id, assigned_tensor, instructions)
    """
    N = len(basic_substructures)
    assignments = []

    # Sort basic substructures by their index (to ensure consistent ordering)
    basic_substructures = [basic_substructures[i] for i in range(N)]
    
    for sat in cluster:
        client_id = sat[0]
        budget = sat[1]  # e.g., 0.25, 0.5, 0.75, 1.0

        # Determine how many slices this satellite can handle
        num_slices = int(round(budget * N))  # N is total number of basic substructures
        num_slices = max(1, min(num_slices, N))  # Ensure at least 1 and at most N

        # Select first `num_slices` substructures (simple strategy)
        selected_indices = list(range(num_slices))
        selected_tensors = [basic_substructures[i] for i in selected_indices]

        # Concatenate selected tensors along the appropriate dimension (e.g., output channels)
        assigned_tensor = torch.cat(selected_tensors, dim=0)

        # Instruction: just the indices of the selected slices
        instructions = {"indices" : selected_indices, "budget": budget, "id_cluster": id_cluster}

        assignments.append({"cid":client_id,"tensor_conc" :assigned_tensor,"instruct": instructions})

    return assignments'''

from math import ceil
from typing import Dict, List

def Num_Basic_Models_for_Cluster(clusters: Dict[int, List[tuple]]) -> Dict[int, int]:
    """
    Calculate the number of basic sub-structures (Lk) for each cluster.

    Args:
        clusters: Dict mapping cluster ID -> list of clients in that cluster.
                  Each client is a dict with at least a 'budget' key (fraction of model it can handle).

    Returns:
        Dict mapping cluster ID -> number of basic sub-structures (Lk) for that cluster.
    """
    Lk_dict = {}
    print(clusters)
    for cluster_id, clients in clusters.items():
        # Extract budgets for all clients in this cluster
        budgets = [client[1] for client in clients]

        if not budgets:
            # If cluster has no clients, set Lk to 0
            Lk_dict[cluster_id] = 0
            continue

        # Minimum budget in the cluster determines the max number of sub-structures
        min_budget = min(budgets)
        print("budgets are ", budgets)
        # Lk = ceil(1 / min_budget) to ensure all satellites can handle at least one sub-structure
        Lk = ceil(1 / min_budget)
         # Cap Lk to a maximum of 8 for practicality
        Lk_dict[cluster_id] = 2

    return Lk_dict

###Mouuuuuhhhhhhhheeeeeem
### lawem na3mlha classe w na3mel dependancy inversions besh n5alliha custimiszed , na3eml interface esmha Planifier donc fel server.fedSN lawem attribute esmou Planifier  w ba3ed depandency inversion 











# Example: 2 dense layers
W = [
    torch.randn(100, 50),  # layer 1
    torch.randn(200, 100)  # layer 2
]
LK = 4
sub_models = partitioning(W, LK)

print(f"Generated {len(sub_models)} basic sub-models")
for i, sm in enumerate(sub_models):
    print(f"Sub-model {i+1} layer shapes:", [w.shape for w in sm])
