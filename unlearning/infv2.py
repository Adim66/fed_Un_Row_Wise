import re
import numpy as np

def influences(client_id: str, log_file: str, influential_indices: list, alpha=1.0, beta=1.0, gamma=1.0):
    """
    Calcule f_{K,i} pour un client K et une liste de sub_indices i
    à partir du fichier de logs généré par aggregate_fit.
    
    Args:
        client_id (str): id du client K
        log_file (str): chemin du fichier de logs
        influential_indices (list[int]): indices i qu'on veut analyser
        alpha, beta, gamma (float): hyperparamètres
    Returns:
        dict {i: f_K,i}
    """
    # Structures de stockage
    cluster_clients = {}   # {round: {cluster_id: [(cid, budget, lk, sub_indices)]}}
    cluster_cos = {}       # {round: {cluster_id: cos_value}}
    
    current_round = None
    current_cluster_id = None

    # === 1. Parsing du fichier de logs ===
    with open(log_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        round_match = re.match(r"=== Round (\d+) ===", line)
        if round_match:
            current_round = int(round_match.group(1))
            cluster_clients[current_round] = {}
            cluster_cos[current_round] = {}
            continue

        cluster_match = re.match(r"Cluster (\d+): cos=([0-9.-]+)", line)
        if cluster_match:
            current_cluster_id = int(cluster_match.group(1))
            cos_val = float(cluster_match.group(2))
            cluster_clients[current_round][current_cluster_id] = []
            cluster_cos[current_round][current_cluster_id] = cos_val
            continue

        client_match = re.match(r"\s*Client ([a-f0-9]+), Budget: ([0-9.]+), lk=([0-9]+), Sub-Indices: (.+)", line)
        if client_match:
            # Sécurité : vérifier que le round et le cluster existent
            if current_round is None or current_cluster_id is None:
                raise ValueError(f"Found client before any round or cluster: {line.strip()}")
            
            cid, budget, lk_val, subs = client_match.groups()
            subs = subs.strip()
            sub_indices = []
            if subs != "N/A":
        # Extraction des sous-indices
              raw_indices = [int(s.strip()) for s in subs.split(",") if s.strip().isdigit()]
        # Conversion : si un sous-indice max = n → couvrir [0..n]
              if raw_indices:
                max_i = max(raw_indices)
                sub_indices = list(range(max_i + 1))
              else:
               sub_indices = []
    
            cluster_clients[current_round][current_cluster_id].append(
        (cid, float(budget), int(lk_val), sub_indices)
    )
    
    # === 2. Calcul des moyennes cosinus par cluster ===
    avg_cluster_cos = {}
    for rnd in cluster_cos:
        for cluster_id, cos_val in cluster_cos[rnd].items():
            if cluster_id not in avg_cluster_cos:
                avg_cluster_cos[cluster_id] = []
            avg_cluster_cos[cluster_id].append(cos_val)

    for cid in avg_cluster_cos:
        avg_cluster_cos[cid] = np.mean(avg_cluster_cos[cid])  # moyenne des cos sur rounds

    # === 3. Calcul f_{K,i} ===
    f_K_i = {}
    
    for i in influential_indices:
        sum_contrib = 0.0
        num_CKi = 0
        budget_K = None

        for rnd in cluster_clients:
            for cluster_id, clients in cluster_clients[rnd].items():
                for cid, budget, lk_val, sub_indices in clients:
                    if cid == client_id and i in sub_indices:
                        print(sub_indices)
                        if budget_K is None:
                            budget_K = budget
                        num_CKi += 1

                        # Clients du cluster qui participent à i
                        L_ij = [l for l in clients if i in l[3]]
                        size_Lij = len(L_ij)
                        if size_Lij == 0:
                            continue
                        delta_sum = sum([alpha * 1 for _ in L_ij])
                        term = 1 - (delta_sum / size_Lij)
                        sum_contrib += term

                        # Ajout contribution moyenne cluster
                        sum_contrib += gamma * avg_cluster_cos.get(cluster_id, 0.0)

        if num_CKi == 0:
            f_K_i[i] = 0.0
        else:
            total = (1 / num_CKi) * (sum_contrib + beta * (budget_K or 0.0))
            f_K_i[i] = total

    return f_K_i
