'''import numpy as np
import re
def compute_forget_vector(client_id: str, log_file: str, n_subs: int, tau: float = 0.1):
    s = np.zeros(n_subs)
    
    with open(log_file, "r") as f:
        lines = f.readlines()
    print(f"Processing log file: {log_file} for client {client_id}")    
    print("lines:", lines)
    for line in lines:
        # Ligne contenant le client voulu
        if f"Client {client_id}" in line:
            # Cherche les sous-indices
            match = re.search(r"Sub-Indices:\s*([0-9,]*)", line)
            if match:
                indices_str = match.group(1)
                if indices_str:  # Pas vide
                    indices = [int(i.strip()) for i in indices_str.split(",") if i.strip().isdigit()]
                    if indices:
                        weight = 1 / len(indices)
                        for i in indices:
                            if 0 <= i < n_subs:
                                s[i] += weight

    # Normalisation
    if np.sum(s) > 0:
        s_hat = s / np.sum(s)
    else:
        s_hat = s  # vecteur nul

    influential_indices = [i for i, v in enumerate(s_hat) if v > tau]

    return influential_indices, s_hat

import numpy as np
import re

def compute_forget_vector(client_id: str, log_file: str, lk: int, tau: float = 0.5):
    """
    Calcule la distribution d'intensité des sous-modèles attribués
    à un client donné dans tout l'historique des logs.
    
    Args:
        client_id (str): ID du client à oublier
        log_file (str): chemin du fichier log
        lk (int): nombre total de sous-modèles (fixe et statique)
        tau (float): seuil de sélection
    
    Returns:
        influential_indices (List[int]): indices influents à oublier
        s_hat (np.ndarray): vecteur de distribution normalisé
    """
    # vecteur de taille lk
    s = np.zeros(lk)

    with open(log_file, "r") as f:
        lines = f.readlines()

    print(f"Processing log file: {log_file} for client {client_id}")    

    for line in lines:
        if f"Client {client_id}" in line:
            # On cherche NumSlices
            match_slices = re.search(r"NumSlices=(\d+)", line)
            if match_slices:
                num_slices = int(match_slices.group(1))
                if num_slices > 0:
                    weight = 1.0 / num_slices
                    # Ajouter l’intensité aux indices de 0 → num_slices-1
                    for i in range(num_slices):
                        if i < lk:
                            s[i] += weight

    # Normalisation
    if np.sum(s) > 0:
        s_hat = s / np.sum(s)
    else:
        s_hat = s

    influential_indices = [i for i, v in enumerate(s_hat) if v > tau]

    return influential_indices, s_hat

'''
import numpy as np
import re

def compute_forget_vector(client_id: str, log_file: str, lk: int, tau: float = 0.1):
    """
    Calcule la distribution d'intensité des sous-modèles attribués
    à un client donné dans tout l'historique des logs.
    
    Args:
        client_id (str): ID du client à oublier
        log_file (str): chemin du fichier log
        lk (int): nombre total de sous-modèles (fixe et statique)
        tau (float): seuil de sélection
    
    Returns:
        influential_indices (List[int]): indices influents à oublier
        s_hat (np.ndarray): vecteur de distribution normalisé
    """
    # vecteur de taille lk
    s = np.zeros(lk)

    with open(log_file, "r") as f:
        lines = f.readlines()

    print(f"Processing log file: {log_file} for client {client_id}")    

    for line in lines:
        if f"Client {client_id}" in line:
            # On cherche lk
            match_slices = re.search(r"lk=(\d+)", line)
            if match_slices:
                num_slices = int(match_slices.group(1))
                if num_slices > 0:
                    weight = 1.0 / num_slices
                    # Ajouter l’intensité aux indices de 0 → num_slices-1
                    for i in range(num_slices):
                        if i < lk:
                            s[i] += weight

    # Normalisation
    if np.sum(s) > 0:
        s_hat = s / np.sum(s)
    else:
        s_hat = s

    influential_indices = [i for i, v in enumerate(s_hat) if v > tau]

    return influential_indices, s_hat
