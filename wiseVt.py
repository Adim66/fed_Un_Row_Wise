import torch
import flwr as fl
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from typing import List, Dict, Tuple
def extract_client_model(
    W: Parameters,
    LK: int,
    num_slices: int
) -> Parameters:
    """
    Extraire un sous-modèle client à partir du modèle global W (Parameters).

    Args:
        W: modèle global fl.common.Parameters.
        LK: nombre total de sous-structures (partition).
        num_slices: combien de sous-structures attribuer à ce client.

    Returns:
        sous-modèle client sous forme de fl.common.Parameters
    """
    # Convertir Parameters en liste de tensors
    W_tensors = [torch.tensor(arr, dtype=torch.float32) for arr in parameters_to_ndarrays(W)]

    client_model = []
    prev_out_indices = None

    for layer_idx, layer_weights in enumerate(W_tensors):
        if layer_weights.ndim == 2:  # ---- poids matrice ----
            n_out, n_in = layer_weights.shape
            slice_out_size = n_out // LK

            # indices de sortie
            out_indices = list(range(num_slices * slice_out_size))
            if num_slices == LK:
                out_indices = list(range(n_out))

            # indices d'entrée
            if layer_idx == 0:
                in_indices = list(range(n_in))
            else:
                in_indices = prev_out_indices

            sub_weights = layer_weights[out_indices, :][:, in_indices]
            client_model.append(sub_weights)

            prev_out_indices = out_indices

        elif layer_weights.ndim == 1:  # ---- biais ----
            continue # Ignorer les biais pour simplifier 

        else:
            raise ValueError(f"Unsupported tensor shape {layer_weights.shape}")

    # Transformer la liste de tensors en numpy arrays
    arrays = [t.detach().cpu().numpy() for t in client_model]

    # Retourner en fl.common.Parameters
    client_parameters = ndarrays_to_parameters(arrays)
    return client_parameters

def partitioning(W: List[torch.Tensor], LK: int) -> List[torch.Tensor]:
    """
    Partition the global model weights into `LK` sub-structures and
    return the concatenated version (all slices combined).
    """
    if LK <= 0:
        return []

    num_layers = len(W)
    merged_sub_model = []

    prev_out_indices = None

    for layer_idx, layer_weights in enumerate(W):
        if layer_weights.ndim == 1:
            # Bias vector
            n_out = layer_weights.shape[0]
            slice_out_size = n_out // LK
            slices = []
            for k in range(LK):
                start = k * slice_out_size
                end = (k + 1) * slice_out_size if k < LK - 1 else n_out
                slices.append(layer_weights[start:end])
            merged_sub_model.append(torch.cat(slices, dim=0))

        elif layer_weights.ndim == 2:
            n_out, n_in = layer_weights.shape
            slice_out_size = n_out // LK
            slices = []
            for k in range(LK):
                out_start = k * slice_out_size
                out_end = (k + 1) * slice_out_size if k < LK - 1 else n_out
                slices.append(layer_weights[out_start:out_end, :])
            merged_sub_model.append(torch.cat(slices, dim=0))

        else:
            raise ValueError(f"Unsupported tensor shape: {layer_weights.shape}")

    return merged_sub_model


'''def assign_substructures_to_clients(
    W: List[torch.Tensor],
    clusters: List[Tuple[object, float]],  # (client, budget)
    lk: int, cluster_id: int
) -> List[Dict]:
    """
    For each client in the cluster, assign a concatenated Parameters
    according to its budget.
    """
    assignments = []

    for client, budget in clusters:
        client_id = client

        # nombre de sous-structures que le client peut gérer
        num_slices = int(round(budget * lk))
        
        num_slices = max(1, min(num_slices, lk))
       
    

        # construire directement le modèle réduit
        params = extract_client_model(W,lk, num_slices)
       
        #juste ,njarreb balek tet7asen 
        instructions = {
            "budget": budget,
            "num_slices": num_slices,
            "lk": lk,
            "cluster_id": cluster_id
        }

        assignments.append({
            "cid": client_id,
            "parameters": params,
            "instruct": instructions,
        })

    return assignments'''
from typing import List, Tuple, Dict, Optional
import torch

def assign_substructures_to_clients(
    W: List[torch.Tensor],
    clusters: List[Tuple[object, float]],  # (client, budget)
    lk: int,
    cluster_id: int,
    nb_slices: Optional[int] = None,
    server_round: Optional[int] = None,
    unlearn_round: Optional[int] = None,
    amclient_to_forgot: Optional[str] = None
) -> List[Dict]:
    """
    Assigne à chaque client du cluster un sous-modèle (substructure)
    basé sur son budget ou sur un nombre de slices explicite.

    Args:
        W: Liste des poids du modèle global.
        clusters: Liste de tuples (client, budget).
        lk: Nombre total de sous-modèles disponibles.
        cluster_id: ID du cluster courant.
        nb_slices: (Optionnel) nombre fixe de sous-structures à assigner
                   à chaque client. Si None → calcul via budget.
    Returns:
        Liste de dictionnaires contenant:
          - cid
          - parameters
          - instruct
    """
    assignments = []


    for client, budget in clusters:
        client_id = client

        # 1️⃣ Si nb_slices est fourni → priorité
        if nb_slices is not None:
            num_slices = nb_slices
        else:
            # 2️⃣ Sinon calcul selon le budget
            num_slices = int(round(budget * lk))
            num_slices = max(1, min(num_slices, lk))  # borne [1, lk]
        
        # 3️⃣ Extraction du sous-modèle correspondant
        params = extract_client_model(W, lk, num_slices)
        
        # 4️⃣ Construction des métadonnées d’instruction
        instructions = {
            "budget": budget,
            "num_slices": num_slices,
            "lk": lk,
            "cluster_id": cluster_id ,
            "server_round": server_round,
            "unlearn_round": unlearn_round
        }
        if amclient_to_forgot is not None:

            params = extract_client_model(W, 1, 1)
            instructions = {
            "budget": budget,
            "num_slices": 1,
            "lk": 1,
            "cluster_id": cluster_id ,
            "server_round": server_round,
            "unlearn_round": unlearn_round,
            "client_to_forgot": amclient_to_forgot
        }
            assignments.append({
            "cid": client_id,
            "parameters": params,
            "instruct": instructions,
        })
            print("client 5dha")
            print(instructions)
            return assignments

       
        assignments.append({
            "cid": client_id,
            "parameters": params,
            "instruct": instructions,
        })

    return assignments
