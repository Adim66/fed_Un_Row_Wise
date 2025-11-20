from typing import List, Tuple, Dict
import flwr as fl
from sympy import evaluate  
import model 
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import logging
import argparse

import wiseVt


logging.basicConfig(level=logging.DEBUG)
# ========== Données d'entraînement factices ==========


def load_full_mnist():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # Normalisation classique MNIST
    ])

    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
   # test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform) ma 7ajtich bih
    print(f"Train dataset size: {len(train_dataset)}")
    return train_dataset

from torch.utils.data import Subset, DataLoader, random_split

def load_data_noniid(global_dataset, client_label, batch_size=128, test_ratio=0.2):
    """
    Charge les donddnées MNIST pour un client spécifique qui ne prend qu'un label particulier.
    """
    # Filtrer les indices correspondant au label du client
    client_indices = [i for i, (_, label) in enumerate(global_dataset) if label == client_label]
    print(f"client de id : {client_label} a {len(client_indices)} exemples pour ")
    # Split train/test local
    total_size = len(client_indices)
    test_size = int(test_ratio * total_size)
    train_size = total_size - test_size

    client_train_indices, client_test_indices = random_split(client_indices, [train_size, test_size])

    # Création des Subsets et DataLoaders
    client_train = Subset(global_dataset, client_train_indices)
    client_test = Subset(global_dataset, client_test_indices)

    train_loader = DataLoader(client_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(client_test, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
import torch
from torch.utils.data import DataLoader, Subset, random_split
import numpy as np
import random

import random
from torch.utils.data import DataLoader, Subset, random_split

def load_data_partial_noniid(global_dataset, client_label, alpha=0.0, batch_size=128, test_ratio=0.2):
    """
    Charge les données MNIST pour un client avec un certain degré de non-IID.
    alpha=0.0 => un seul label
    alpha=1.0 => données uniformes (IID)
    """
    all_indices = list(range(len(global_dataset)))
    labels = [label for _, label in global_dataset]
    
    # Indices pour le label principal
    main_indices = [i for i, l in enumerate(labels) if l == client_label]
    
    # Indices pour autres labels
    other_indices = [i for i, l in enumerate(labels) if l != client_label]

    # Mélange partiel selon alpha
    n_main = int((1 - alpha) * len(main_indices))
    n_other = int(alpha * len(other_indices) / 10)  # équilibrage

    selected_indices = random.sample(main_indices, n_main) + random.sample(other_indices, n_other)
    random.shuffle(selected_indices)

    # Split train/test local
    total_size = len(selected_indices)
    test_size = int(test_ratio * total_size)
    train_size = total_size - test_size

    client_train_indices, client_test_indices = random_split(selected_indices, [train_size, test_size])

    # Subsets et DataLoaders
    client_train = Subset(global_dataset, client_train_indices)
    client_test = Subset(global_dataset, client_test_indices)

    train_loader = DataLoader(client_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(client_test, batch_size=batch_size, shuffle=False)

    print(f"Client {client_label}: {len(selected_indices)} exemples, α={alpha}")
    return train_loader, test_loader


def load_data_iid(global_dataset, num_clients=20 , client_id=None, batch_size=128, test_ratio=0.2):
    """
    Partitionne MNIST de manière IID entre num_clients.
    Chaque client reçoit une fraction aléatoire équilibrée des données.
    """
    total_size = len(global_dataset)
    # Taille approx des données par client
    client_size = total_size // num_clients  

    # Découpage aléatoire en num_clients subsets
    subsets = random_split(global_dataset, [client_size] * num_clients)

    # Dataset spécifique à ce client
    client_dataset = subsets[client_id]

    # Split train/test
    train_size = int((1 - test_ratio) * len(client_dataset))
    test_size = len(client_dataset) - train_size
    client_train, client_test = random_split(client_dataset, [train_size, test_size])

    # DataLoaders
    train_loader = DataLoader(client_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(client_test, batch_size=batch_size, shuffle=False)

    print(f"Client {client_id} a {len(client_train)} exemples train et {len(client_test)} exemples test (IID).")
    return train_loader, test_loader
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np
import torch

def load_data_mixed(global_dataset, num_clients=10, client_id=None, batch_size=128, test_ratio=0.2, iid_ratio=0.04):
    """
    Partitionne MNIST de manière hybride :
    - iid_ratio fraction des données de manière IID
    - (1-iid_ratio) fraction de manière extrême non-IID (ex: par label)
    """
    total_size = len(global_dataset)
    indices = np.arange(total_size)
    labels = np.array([global_dataset[i][1] for i in range(total_size)])  # extraire labels

    # ===== IID portion =====
    iid_size = int(iid_ratio * total_size)
    iid_indices = np.random.choice(indices, iid_size, replace=False)

    # ===== Non-IID portion =====
    non_iid_size = total_size - iid_size
    remaining_indices = np.setdiff1d(indices, iid_indices)
    # Tri par label pour créer non-IID extrême
    sorted_labels = labels[remaining_indices]
    non_iid_indices = remaining_indices[np.argsort(sorted_labels)]

    # Découpage en clients
    iid_subsets = np.array_split(iid_indices, num_clients)
    non_iid_subsets = np.array_split(non_iid_indices, num_clients)

    # Fusion pour ce client
    client_indices = np.concatenate([iid_subsets[client_id], non_iid_subsets[client_id]])
    np.random.shuffle(client_indices)

    # Création du subset PyTorch
    client_dataset = Subset(global_dataset, client_indices)

    # Split train/test
    train_size = int((1 - test_ratio) * len(client_dataset))
    test_size = len(client_dataset) - train_size
    client_train, client_test = random_split(client_dataset, [train_size, test_size])

    # DataLoaders
    train_loader = DataLoader(client_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(client_test, batch_size=batch_size, shuffle=False)

    print(f"Client {client_id} a {len(client_train)} train et {len(client_test)} test (IID ratio={iid_ratio}).")
    return train_loader, test_loader



# ========== Utilitaires pour manipuler les poids ==========
def set_weights(model: nn.Module, weights: List[np.ndarray]):
    with torch.no_grad():
        for param, w in zip(model.parameters(), weights):
            param.data = torch.tensor(w, dtype=param.dtype)

def get_weights(model: nn.Module) -> List[np.ndarray]:
    return [param.detach().numpy() for param in model.parameters()]

# ========== Entraînement local ==========
def train(model, dataloader, epochs=1, lr=0.005):
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        running_loss = 0.0
        num_batches = 0
        for x, y in dataloader:
            x = x.view(x.size(0), -1)
            optimizer.zero_grad()
            output = model(x)

            loss = loss_fn(output, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / num_batches
        print(f"[Epoch {epoch+1}/{epochs}] Loss: {avg_loss:.4f}")
          # Optionnel : évaluer après chaque epoch

def evaluation(model, dataloader):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.view(x.size(0), -1)
            outputs = model(x)
            loss = loss_fn(outputs, y)
            total_loss += loss.item() * x.size(0)

            _, predicted = torch.max(outputs, dim=1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
'''def model_adapt(model, new_weights: list, LK: int, num_slices: int):
    state_dict = model.state_dict()
    adapted_state_dict = {}
    masks = {}

    for idx, (key, param) in enumerate(state_dict.items()):
        w = torch.tensor(new_weights[idx], dtype=torch.float32)

        if w.ndim == 2:
            n_out, n_in = param.shape
            slice_size = n_out // LK
            active_out = slice_size * num_slices
            print(f"Pour {key}: active_out = {active_out} sur {n_out}")
            print("lk et num_slices sont : ", LK, num_slices)
            w_full = torch.zeros_like(param)
            w_full[:active_out, :] = w
            adapted_state_dict[key] = w_full

            # masque pour bloquer les neurones restants
            mask = torch.zeros_like(param, dtype=torch.bool)
            mask[:active_out, :] = 1
            masks[key] = mask

        elif w.ndim == 1:
            n_out = param.shape[0]
            slice_size = n_out // LK
            active_out = slice_size * num_slices

            b_full = torch.zeros_like(param)
            b_full[:active_out] = w
            adapted_state_dict[key] = b_full

            mask = torch.zeros_like(param, dtype=torch.bool)
            mask[:active_out] = 1
            masks[key] = mask

    model.load_state_dict(adapted_state_dict)

    # 🔒 On gèle les parties hors-slice (zéros → pas de gradient)
    for name, p in model.named_parameters():
        if name in masks:
            p.register_hook(lambda grad, mask=masks[name]: grad * mask)

    return model'''

import torch
import numpy as np

import torch
def build_slice_from_parameters(global_model, parameters, LK, num_slices):
    """
    Crée une copie du modèle global (model_slice) et injecte dans cette copie
    uniquement les parties actives reçues dans `parameters`.
    - global_model: torch.nn.Module (self.model)
    - parameters: list/ndarray list (ndarrays from Flower) corresponding to global layers
    - LK: total slices
    - num_slices: how many slices this client has
    Returns: model_slice (torch.nn.Module), info dict with active_out_by_layer
    """
    model_slice = np.copy.deepcopy(global_model)  # working model to train
    state = model_slice.state_dict()
    nds = [np.array(x, copy=False) for x in parameters]  # ensure numpy arrays
    tensors = [torch.tensor(x, dtype=torch.float32) for x in nds]

    active_out_by_layer = []  # to know which rows were active for each weight layer
    w_idx = 0
    prev_active_out = None

    for key, param in global_model.state_dict().items():
        if "weight" not in key:
            # bias or others: leave as in global_model (we will not overwrite)
            continue

        # received tensor for this layer
        w_recv = tensors[w_idx]
        w_idx += 1

        # global dims
        n_out, n_in = param.shape
        slice_size = n_out // LK
        target_active_out = slice_size * num_slices if num_slices < LK else n_out

        # determine how many columns (inputs) are active:
        # for first layer, use full input width; for others, align to prev_active_out
        active_in = n_in if prev_active_out is None else prev_active_out

        # safety clamp if received smaller/larger than expected
        use_out = min(target_active_out, w_recv.shape[0])
        use_in = min(active_in, w_recv.shape[1])

        # create zero block and copy received slice into its top-left region
        w_full = torch.zeros_like(param)
        # inject rows 0:use_out and cols 0:use_in
        w_full[:use_out, :use_in] = w_recv[:use_out, :use_in]

        # set this weight in model_slice
        state[key] = w_full
        prev_active_out = use_out
        active_out_by_layer.append(use_out)

    # load updated state into model_slice
    model_slice.load_state_dict(state)
    return model_slice, active_out_by_layer

def copy_slice_back_to_self_model(self_model, trained_slice, active_out_by_layer, LK, num_slices):
    """
    Copie uniquement les parties actives (rows/cols) de trained_slice dans self_model,
    en conservant les autres poids de self_model inchangés.
    """
    self_state = self_model.state_dict()
    slice_state = trained_slice.state_dict()
    prev_active_out = None
    w_idx = 0

    for key, param in self_state.items():
        if "weight" not in key:
            continue  # skip biases
        trained_w = slice_state[key]  # full-size tensor (we built it zero-padded)
        # how many rows were active for this layer (from active_out_by_layer)
        use_out = active_out_by_layer[w_idx]
        # columns to copy = prev_active_out (input count), or full input if first layer
        n_out, n_in = param.shape
        active_in = n_in if prev_active_out is None else prev_active_out
        use_in = min(active_in, trained_w.shape[1])
        # copy only the active rectangle into self_state
        new_param = param.clone()
        new_param[:use_out, :use_in] = trained_w[:use_out, :use_in]
        self_state[key] = new_param
        prev_active_out = use_out
        w_idx += 1

    # load into self_model
    self_model.load_state_dict(self_state)
    return self_model

# Example fit method inside your client class

import torch

import torch
import torch.nn as nn
from typing import List

import torch
import torch.nn as nn
from typing import List

'''def inject_subweights(model: nn.Module, sub_weights: List, LK: int, num_slices: int):
    """
    Injecte les sous-poids envoyés par le serveur dans un modèle complet.
    sub_weights peut être une liste de numpy.ndarray ou de torch.Tensor.

    Args:
        model: modèle PyTorch complet côté client
        sub_weights: liste de tensors ou numpy arrays [w0_sub, w1_sub, w2_sub,...]
        LK: nombre total de tranches par couche
        num_slices: nombre de tranches actives pour ce client

    Returns:
        model mis à jour avec les sous-poids injectés
    """
    prev_active_out = None
    sw_idx = 0

    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            n_out, n_in = layer.weight.shape
            chunk_size = n_out // LK
            active_out = num_slices * chunk_size

            # convertir numpy en torch si nécessaire
            W_sub = sub_weights[sw_idx]
            if isinstance(W_sub, np.ndarray):
                W_sub = torch.tensor(W_sub, dtype=layer.weight.dtype)

            sw_idx += 1

            if prev_active_out is None:
                # première couche : toutes les colonnes
                layer.weight.data[:active_out, :] = W_sub
            else:
                # padding si W_sub a moins de colonnes que n_in
                layer.weight.data[active_out, :][:, prev_active_out]= W_sub

            prev_active_out = list(range(active_out))

    return model
'''
def inject_subweights(model: nn.Module, sub_weights: List, LK: int, num_slices: int):
    """
    Injecte les sous-poids envoyés par le serveur dans un modèle complet.
    Les colonnes non mises à jour restent inchangées.
    """
    prev_active_out = None
    sw_idx = 0

    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            n_out, n_in = layer.weight.shape
            chunk_size = n_out // LK
            active_out = num_slices * chunk_size

            # convertir numpy en torch si nécessaire
            W_sub = sub_weights[sw_idx]
            if isinstance(W_sub, np.ndarray):
                W_sub = torch.tensor(W_sub, dtype=layer.weight.dtype)

            sw_idx += 1

            # clone des poids actuels
            temp = layer.weight.data.clone()

            if prev_active_out is None:
                # première couche : remplacer toutes les colonnes des lignes actives
                temp[:active_out, :] = W_sub
            else:
                # remplacer uniquement les colonnes actives correspondantes
                temp[:active_out, :][:, prev_active_out] = W_sub

            # injecter
            layer.weight.data = temp

            # mettre à jour les indices pour la couche suivante
            prev_active_out = list(range(active_out))

    return model


def model_adapt(model, new_weights: list, LK: int, num_slices: int):
    """
    Injecte les poids reçus dans les parties assignées des couches du modèle local,
    bloque les neurones inactifs et laisse les biais intacts.

    Args:
        model: modèle PyTorch local complet
        new_weights: liste de tenseurs reçus pour chaque layer (weights uniquement, pas biais)
        LK: nombre total de sous-structures
        num_slices: combien de sous-structures assigner à ce client
    """
    state_dict = model.state_dict()
    adapted_state_dict = {}

    prev_active_out = None  # Pour aligner les entrées avec la sortie précédente

    w_idx = 0  # index pour parcourir new_weights

    for key, param in state_dict.items():
        if "weight" in key:
            w = torch.tensor(new_weights[w_idx], dtype=torch.float32)
            w_idx += 1

            if w.ndim != 2:
                raise ValueError(f"Expected weight matrix for {key}, got shape {w.shape}")

            n_out, n_in = param.shape
            slice_size = n_out // LK
            active_out = slice_size * num_slices
            active_in = n_in if prev_active_out is None else prev_active_out

            # Créer une matrice initialisée à zéro pour bloquer les neurones inactifs
            w_full = torch.zeros_like(param)

            # Injecter uniquement la partie active
            w_full[:active_out, :active_in] = w[:active_out, :active_in]

            adapted_state_dict[key] = w_full
            prev_active_out = active_out  # Pour la prochaine couche

        else:
            # garder les biais intacts
            adapted_state_dict[key] = param.clone()

    model.load_state_dict(adapted_state_dict)
    return model

import torch
import torch.nn as nn

def adapt_one_shot(model, num_slices: int, lk: int):
    """
    Adapte le modèle pour que seulement num_slices/lk des neurones 
    de chaque couche soient actifs et entraînables.

    Args:
        model (nn.Module): le modèle PyTorch à adapter
        num_slices (int): nombre de tranches actives par couche
        lk (int): nombre total de tranches par couche

    Returns:
        model (nn.Module): le modèle original mais avec masquage des poids
                           et blocage des gradients pour les neurones inactifs
    """
    masks = []  # stocker les masques pour réutilisation

    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            n_out, n_in = layer.weight.shape  # [n_out, n_in]
            
            # 1️⃣ Déterminer les neurones actifs
            chunk_size_out = n_out // lk
            active_out = num_slices * chunk_size_out
            
            # Masque pour les poids (lignes = neurones de sortie)
            mask_w = torch.zeros_like(layer.weight)
            mask_w[:active_out, :] = 1.0
            
            # Masque pour le biais
            mask_b = torch.zeros_like(layer.bias)
            mask_b[:active_out] = 1.0
            
            # Appliquer le masque au poids (forward)
            layer.weight.data *= mask_w
            layer.bias.data *= mask_b

            # Empêcher le calcul de gradients pour les neurones gelés
            def hook_fn(grad, mask_w=mask_w, mask_b=mask_b):
                g_w = grad[0] * mask_w
                g_b = grad[1] * mask_b
                return (g_w, g_b)

            # Masquer les gradients pendant backward
            layer.weight.register_hook(lambda g, mask_w=mask_w: g * mask_w)
            layer.bias.register_hook(lambda g, mask_b=mask_b: g * mask_b)

            masks.append((mask_w, mask_b))

    return model, masks
def unmask_model(model):
    """
    Supprime tous les hooks et débloque les poids gelés,
    pour que le modèle soit entièrement entraînable.
    """
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            # Débloquer les poids et biais
            layer.weight.requires_grad = True
            layer.bias.requires_grad = True
            
            # Supprimer les hooks
            if hasattr(layer.weight, "_backward_hooks"):
                layer.weight._backward_hooks.clear()
            if hasattr(layer.bias, "_backward_hooks"):
                layer.bias._backward_hooks.clear()
    return model

import torch
import numpy as np
def test_subweights_fit(model: torch.nn.Module, sub_weights: List, LK: int, num_slices: int):
    """
    Vérifie si les sub_weights reçus par le client correspondent à son modèle complet
    en termes de tranches actives et dimensions.

    Args:
        model: modèle complet côté client
        sub_weights: liste de numpy arrays ou torch.Tensor envoyés par le serveur
        LK: nombre total de tranches par couche
        num_slices: nombre de tranches actives pour ce client

    Returns:
        None. Affiche les mismatches détectés.
    """
    prev_active_out = None
    sw_idx = 0

    for layer_idx, layer in enumerate(model.modules()):
        if isinstance(layer, torch.nn.Linear):
            n_out, n_in = layer.weight.shape
            chunk_size = n_out // LK
            active_out = num_slices * chunk_size

            if sw_idx >= len(sub_weights):
                print(f"⚠️ sub_weights list trop courte pour la couche {layer_idx}")
                break

            W_sub = sub_weights[sw_idx]
            if isinstance(W_sub, np.ndarray):
                W_sub = torch.tensor(W_sub, dtype=layer.weight.dtype)

            # déterminer les colonnes attendues
            if prev_active_out is None:
                expected_shape = (active_out, n_in)
            else:
                expected_shape = (active_out, len(prev_active_out))

            # comparer
            if W_sub.shape != expected_shape:
                print(f"❌ Mismatch détecté à la couche {layer_idx}:")
                print(f"   Sub_weight shape = {W_sub.shape}, attendu = {expected_shape}")
            else:
                print(f"✅ Couche {layer_idx} OK : shape = {W_sub.shape}")

            prev_active_out = list(range(active_out))
            sw_idx += 1
import torch

'''def orient_parameters_toward_client(global_params, client_model, lr=0.01):
    """
    Oriente les paramètres globaux vers l'espace du client local.
    Args:
        global_params: liste de tensors (poids globaux)
        client_model: modèle torch déjà entraîné localement (1 epoch)
        lr: intensité de la déviation (0.01-0.1 typiquement)
    Returns:
        liste de tensors orientés vers le client
    """
    client_params = [p.data.clone() for p in client_model.parameters()]
    oriented_params = []

    for g, c in zip(global_params, client_params):
        # différence directionnelle normalisée
        delta = c - g
        norm = torch.norm(delta) + 1e-8
        step = lr * delta / norm

        # vecteur orienté
        new_param = g + step
        oriented_params.append(new_param.clone())

    return oriented_params
'''
def orient_parameters_toward_client(global_params, local_model, lr=0.05):
    """
    Oriente les paramètres globaux vers ceux du modèle local du client
    (pour la phase d'unlearning orienté).
    """
    local_weights = get_weights(local_model)  # Liste de np.ndarray
    new_params = []

    for g, l in zip(global_params, local_weights):
        # On convertit les deux en np.ndarray (si jamais ce sont des torch.Tensor ou list)
        g = np.array(g)
        l = np.array(l)

        # Vérifier la compatibilité
        if g.shape != l.shape:
            print(f"[WARN] Shape mismatch: global {g.shape}, local {l.shape}")
            # Option : on peut redimensionner ou ignorer
            continue

        # Mouvement orienté : g ← g + lr * (l - g)
        step = lr * (l - g)
        new_param = g + step
        new_params.append(new_param)

    return new_params

def check_subweights(global_weights, sub_weights, lk, num_slices):
    """
    Vérifie si sub_weights peuvent correspondre aux blocs de global_weights.
    Affiche la taille de chaque bloc et du sub_weight correspondant.
    
    Args:
        global_weights (list[np.ndarray]): poids complets du modèle
        sub_weights (list[np.ndarray]): sous-poids reçus du serveur
        lk (int): nombre total de tranches par couche
        num_slices (int): nombre de tranches actives
    """
    sub_idx = 0
    for layer_idx, W in enumerate(global_weights):
        # on skip les biais
        if len(W.shape) == 1:
            print(f"Layer {layer_idx} is bias, size={W.shape}, skip")
            continue
        
        n_out, n_in = W.shape
        out_block = n_out // lk
        in_block  = n_in // lk

        print(f"\nLayer {layer_idx} - full weight shape: {W.shape}")
        for out_slice in range(num_slices):
            for in_slice in range(num_slices):
                out_start = out_slice * out_block
                out_end   = (out_slice + 1) * out_block
                in_start  = in_slice * in_block
                in_end    = (in_slice + 1) * in_block

                block_shape = (out_end - out_start, in_end - in_start)
                print(f"  Expected block [{out_start}:{out_end}, {in_start}:{in_end}] shape={block_shape}")

                if sub_idx >= len(sub_weights):
                    print("  ⚠️ sub_weights list too short!")
                    continue

                sw_shape = sub_weights[sub_idx].shape
                print(f"    sub_weight[{sub_idx}] shape={sw_shape}")

                if sw_shape != block_shape:
                    print("    ❌ Mismatch detected!")
                else:
                    print("    ✅ OK")
                sub_idx += 1

# -------------------
# Exemple d'utilisation

# suppose global_weights = get_weights(self.model)
# sub_weights = parameters  # venant du serveur
# lk = 2
# num_slices = 1

# check_subweights(global_weights, sub_weights, lk, num_slices)
# ...existing code...
def orient_par1_toward_model(par1, model, x: float = 0.05, mode: str = "global"):
    """
    Orient par1 toward the weight vectors of `model` by factor x and
    return a new list with the same shapes as par1.
    - par1: list/tuple of np.ndarray / torch.Tensor / fl.common.Parameters
    - model: torch.nn.Module (used to extract target weights)
    - x: float in [0,1] intensity of orientation (0 = no change, 1 = become target)
    - mode: "global" (flatten all params and move globally) or "per_param" (paramwise)
    Returns: list[np.ndarray] with the same shapes as the input par1
    """
    import flwr as _fl
    # normalize par1 to list of numpy arrays and keep shapes
    if isinstance(par1, _fl.common.Parameters):
        par_list = _fl.common.parameters_to_ndarrays(par1)
    else:
        par_list = [p.detach().cpu().numpy() if hasattr(p, "detach") else np.array(p) for p in par1]

    shapes = [p.shape for p in par_list]
    dtypes = [p.dtype for p in par_list]

    # get model weights flattened
    model_ws = get_weights(model)  # existing helper returns list[np.ndarray]
    model_list = [np.array(w, copy=False) for w in model_ws]

    if mode == "global":
        # flatten both sides
        flat_par = np.concatenate([p.reshape(-1) for p in par_list]).astype(np.float32)
        flat_model = np.concatenate([m.reshape(-1) for m in model_list]).astype(np.float32)

        N = flat_par.size
        M = flat_model.size
        # resize model vector to match par length (np.resize repeats/truncates)
        if M != N:
            flat_model_resized = np.resize(flat_model, N)
        else:
            flat_model_resized = flat_model

        new_flat = flat_par + x * (flat_model_resized - flat_par)

        # reconstruct into original shapes
        out = []
        idx = 0
        for sh, dt in zip(shapes, dtypes):
            size = int(np.prod(sh))
            seg = new_flat[idx: idx + size].reshape(sh).astype(dt)
            out.append(seg)
            idx += size
        return out

    # per_param mode: do paramwise interpolation, partial copy when shapes differ
    out = []
    for i, ref in enumerate(par_list):
        ref = np.array(ref, copy=True)
        tgt = model_list[i] if i < len(model_list) else None
        if tgt is None:
            out.append(ref.copy())
            continue
        tgt = np.array(tgt)
        if ref.shape == tgt.shape:
            out.append((ref + x * (tgt - ref)).astype(ref.dtype))
            continue
        # partial merge for mismatched shapes (copy min dims and interpolate)
        merged = ref.copy()
        if ref.ndim == tgt.ndim == 2:
            m0 = min(ref.shape[0], tgt.shape[0])
            m1 = min(ref.shape[1], tgt.shape[1])
            merged[:m0, :m1] = (ref[:m0, :m1] + x * (tgt[:m0, :m1] - ref[:m0, :m1]))
        elif ref.ndim == tgt.ndim == 1:
            m0 = min(ref.shape[0], tgt.shape[0])
            merged[:m0] = (ref[:m0] + x * (tgt[:m0] - ref[:m0]))
        # else: incompatible dims -> keep ref unchanged
        out.append(merged.astype(ref.dtype))
    return out
# ...existing code...
# ========== Client Flower ==========
class BudgetClient(fl.client.NumPyClient):
    def __init__(self, client_id: int, num_clients: int) :
        self.client_id = client_id
        self.num_clients = num_clients
        print(f"Client ID: {self.client_id}, Total Clients: {self.num_clients}")
        self.train_dataset = load_full_mnist()
        self.local_data,self.test_dataset = load_data_iid(self.train_dataset,self.num_clients,self.client_id)
        self.model = self.build_full_model()




    





    def build_full_model(self):
     model = nn.Sequential(
        nn.Linear(784, 256),   # poids (784,128) + biais (128,)
        nn.ReLU(),
        nn.Linear(256, 128),    # poids (128,64) + biais (64,)
        nn.ReLU(),
        nn.Linear(128, 10)      # poids (64,10) + biais (10,)
        # Pas d'activation finale car CrossEntropyLoss attend logits
     )
     return model
    
    def fit(self, parameters: fl.common.Parameters, config: dict):
     print("hhhhopa")
     model =  self.model
     sub_w=config.get("num_slices")
     lk=config.get("lk")
     id=config.get("client_to_forgot","None")
     print("tahabt")
     print(id)
     test_subweights_fit(model, parameters,lk,sub_w)
     first_three_layers = list(model.children())[:3]

     for i, layer in enumerate(first_three_layers):
       if hasattr(layer, "weight") and layer.weight is not None:
        print(f"Layer {i} weight shape: {layer.weight.shape}")
       if hasattr(layer, "bias") and layer.bias is not None:
        print(f"Layer {i} bias shape: {layer.bias.shape}")

     print(type(parameters))
     for i, arr in enumerate(parameters[:3]):
        print(f"Layer {i} shape: {arr.shape}, type: {type(arr)}")
     # Cas où on ignore l'entraînement (unlearning)
     dont_care = config.get("unlearn", False)
     if dont_care:
        return parameters, len(self.local_data), {
            "cluster_id": config.get("cluster_id", "unknown"),
            "sub_indices": sub_w,
            "id": self.client_id
        }
     client_to_forgot = config.get("client_to_forgot", None)
     unlearn_round = config.get("unlearn_round", -1)
     server_round = config.get("server_round", 0)
     print("le client a oublier est :")
     print(client_to_forgot)
     print("lseerver round est :"
           )   
     print(server_round) 

     print(client_to_forgot)
     if client_to_forgot is not None:
        print("client to forgot")
        print(self.client_id)
        print(f"[Unlearning] Client {self.client_id} détecté comme à oublier au round {server_round}.")
        print("→ Injection des paramètres sans entraînement.")

        # Injection simple pour maintenir cohérence structurelle
        self.model = inject_subweights(self.model, parameters, lk, sub_w)
        
        # Optionnel : évaluation (juste pour log)
        eval_loss, eval_accuracy = evaluation(self.model, self.test_dataset)
        print(f"[Client {self.client_id}] (Unlearning Eval) Loss: {eval_loss:.4f}, Accuracy: {eval_accuracy:.4f}")

        # On retourne les mêmes poids (pas d’entraînement)
        updated_arrays = get_weights(self.model)
        return updated_arrays, len(self.local_data), {
            "cluster_id": config.get("cluster_id", "unknown"),
            "num_slices": sub_w,
            "budget": config.get("budget", "unknown"),
            "id": self.client_id,
            "lk": lk,
            "unlearned": True
        }

     print("pppp")
     lk = config.get("lk")          
     num_slices = config.get("num_slices")  
     sub_weights = parameters  # déjà en liste numpy si tu utilises Flower
     global_weights = get_weights(self.model)
     self.model = inject_subweights(self.model ,sub_weights, lk, num_slices)
     model_trained,masks=adapt_one_shot(self.model,num_slices,lk)                  # combien de sous-structures pour ce client
     #model = model_adapt(model, parameters, lk, num_slices)
     server_round = config.get("server_round", 0)
     unlearn_round = config.get("unlearn_round", 7)
     print("hamzaoui")
     
     
     train(model_trained, self.local_data, epochs=config.get("epochs", 3))
     
    
  

 
     
    # 6️⃣ Évaluation (optionnel)
     self.model=unmask_model(model_trained)
     eval_loss, eval_accuracy = evaluation(self.model, self.test_dataset)
     print(f"[Client {self.client_id}] Évaluation - Loss: {eval_loss:.4f}, Accuracy: {eval_accuracy:.4f}")

     # 7️⃣ Récupérer les poids entraînés et convertir en Parameters
  # Mettre à jour self.model avec les nouveaux poids
     updated_arrays = get_weights(self.model)

    # 8️⃣ Retourner paramètres mis à jour + métadonnées
     return updated_arrays, len(self.local_data), {
        "cluster_id": config.get("cluster_id", "unknown"),
        "num_slices": sub_w,
        "budget": config.get("budget", "unknown"),
        "id": self.client_id,
        "lk": lk,
    }


    '''def fit(self, parameters, config):
     print("ba")
     dont_care=config.get("unlearn", False) 
     if dont_care:
         
         print("adimospa")
         return parameters, len(self.local_data), {
        "cluster_id": config.get("cluster_id", "unknown"),
        "sub_indices": config.get("sub_indices", ""),
        "id": self.client_id
    }
    # 1. Récupérer la sous-structure envoyée par le serveur (ex: "0,1,2") et la convertir en liste d'entiers
     sub_indices = list(map(int, config.get("sub_indices", "").split(",")))
     if sub_indices == []:
           print("BBBBBBBBBBBbBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB")
           return parameters, len(self.local_data), {
        "cluster_id": config.get("cluster_id", "unknown"),
        "sub_indices": config.get("sub_indices", ""),
        "id": self.client_id
    }
     print("Adimospa")
     print(f"params de types :{type(parameters)}")
   
    # 2. Construire un modèle complet avec l'architecture globale (toutes les couches)
     model = self.build_full_model()

    # 3. Appliquer les poids globaux reçus à ce modèle (chaque client reçoit le même modèle complet)
     set_weights(model, parameters)

    # 4. Geler (freeze) un certain pourcentage de couches cachées selon la sous-structure reçue
     self.freeze_layers_by_percentage(model, sub_indices)
     print(f"données de ce client est : {len(self.local_data.dataset)} exemples")
     train(model, self.local_data, epochs=config.get("epochs", 5))
     eval_loss, eval_accuracy = evaluation(model, self.test_dataset)
     print(f"[Client {self.client_id}] Évaluation - Loss: {eval_loss:.4f}, Accuracy: {eval_accuracy:.4f}")
  
     
    # 7. Extraire les poids entraînés du modèle après entraînement
     updated_parameters = get_weights(model)
     print("------------------------------------------------------------------------")
     print(f"updated est de type: {type(updated_parameters)}")
     print(f"type of elements : {type(updated_parameters[0])}")
     print(f"[DEBUG] Après entraînement - nombre de tensors: {len(updated_parameters)}")
    # 8. Retourner :
    #    - les nouveaux poids,
    #    - le nombre d'exemples utilisés,
    #    - les métadonnées utiles (cluster_id, sous-structure utilisée)
     return updated_parameters, len(self.local_data), {
        "cluster_id": config.get("cluster_id", "unknown"),
        "sub_indices": config.get("sub_indices", ""),
        "id": self.client_id
    }'''
    def evaluate(self, parameters, config):
      print("------------------------------- d5alnaaa ll evalluation ---------------------------------")
      model = self.model
    
    # 2. Charger les poids globaux dans le modèle
      set_weights(model, parameters)
      
    # 3. Mettre le modèle en mode évaluation
      model.eval()
      mini_batch_size = 16  # ou autre taille que tu souhaites
      indices = list(range(min(mini_batch_size, len(self.local_data.dataset))))  # prendre les premiers mini_batch_size indices
      mini_subset = Subset(self.local_data.dataset, indices) 
      mini_dataloader = DataLoader(mini_subset, batch_size=mini_batch_size, shuffle=False)
    # 4. Utiliser ta fonction d’évaluation locale
      loss, accuracy = evaluation(model, self.test_dataset)
      print(f"[Client {self.client_id}] Évaluation - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
    # 5. Retourner la loss, le nombre d’exemples, et les métriques (par ex. accuracy)
      return loss, len(self.local_data.dataset), {"accuracy": accuracy}

    def freeze_layers_by_percentage(self,model, sub_indices):
        total_subparts = 10
        percent = len(sub_indices) / total_subparts  # ex: 0.2 si 2 sur 10

    # Obtenir les couches (modules) du modèle sauf entrée et sortie (exemple)
        children = list(model.children())  # récupère la liste des sous-modules

    # Supposons que la 1ère couche est d'entrée, la dernière de sortie
        hidden_layers = children[1:-1]
        num_to_keep = int(len(hidden_layers) * percent)

    # On garde les premières num_to_keep couches cachées entraînables
        for i, layer in enumerate(children):
          if i == 0 or i == len(children) - 1:
              for param in layer.parameters():
                 param.requires_grad = True
          elif i - 1 < num_to_keep:
              for param in layer.parameters():
                 param.requires_grad = True
          else:
              for param in layer.parameters():
                 param.requires_grad = False
   

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--client_id", type=int, required=True)
    parser.add_argument("--num_clients", type=int, default=4)
    args = parser.parse_args()

    client_instance = BudgetClient(client_id=args.client_id, num_clients=args.num_clients)
    fl.client.start_numpy_client(server_address="localhost:8080", client=client_instance)