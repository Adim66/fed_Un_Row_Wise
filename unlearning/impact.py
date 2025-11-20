import re

def influences(client_id: str, log_file: str, influential_indices: list, alpha=1.0, beta=1.0, gamma=1.0):
    """
    Calcule f_{K,i} pour un client K et une liste de sub_indices i
    à partir du fichier de logs généré par aggregate_fit.
    """
    # === Lecture du log ===
    cluster_clients = {}  # {round: {cluster_id: [(cid, budget, sub_indices)]}}
    cluster_cos = {}      # {round: {cluster_id: cos_value}}

    current_round = None
    current_cluster_id = None

    with open(log_file, "r") as f:
        for line in f:
            line = line.strip()
            round_match = re.match(r"=== Round (\d+) ===", line)
            if round_match:
                current_round = int(round_match.group(1))
                if current_round not in cluster_clients:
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

            client_match = re.match(
                r"Client ([a-f0-9]+), Budget: ([0-9.]+), lk=[0-9]+, Sub-Indices: (\d+)", line
            )
            if client_match:
                cid, budget, sub_index = client_match.groups()
                cluster_clients[current_round][current_cluster_id].append(
                    (cid, float(budget), list(range(int(sub_index))))
                )

    # === Calcul f_{K,i} avec logs ===
    f_K_i = {}

    for i in influential_indices:
        print(f"\n=== Calcul de f_{client_id},{i} ===")
        sum_contrib = 0.0
        num_CKi = 0
        budget_K = None

        for rnd, clusters in cluster_clients.items():
            for cluster_id, clients in clusters.items():
                found = [(cid, budget, sub_indices) for cid, budget, sub_indices in clients 
                         if cid == client_id and i in sub_indices]
                if not found:
                    continue

                cid_K, budget_K, _ = found[0]
                num_CKi += 1
                print(f"\nRound {rnd}, Cluster {cluster_id}, Budget K={budget_K}, Cos={cluster_cos[rnd][cluster_id]}")

                L_ij = [(cid, sub) for cid, _, sub in clients if i in sub]
                size_Lij = len(L_ij)
                delta_sum = sum(alpha for l_cid, _ in L_ij if l_cid != client_id)
                term = 1 - delta_sum / size_Lij

                print(f"  Clients dans L_ij: {[cid for cid, _ in L_ij]}")
                print(f"  delta_sum={delta_sum}, term={term}")

                contribution = term + beta * budget_K + gamma * cluster_cos[rnd][cluster_id]
                print(f"  Contribution totale cluster={contribution}")
                sum_contrib += contribution
        
        if num_CKi == 0:
            f_K_i[i] = 0.0
        else:
            f_K_i[i] = sum_contrib/num_CKi
        print(f"f_{client_id},{i} = {f_K_i[i]}")

    return f_K_i
