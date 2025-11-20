import os
import re
from collections import defaultdict

def Ek(SUB_WEEK, client_to_forget, log_file):
    """
    Pour chaque sub_index dans SUB_WEEK, retourne les clients partageant
    ce sub_index avec client_to_forget dans le même cluster.
    
    Args:
        SUB_WEEK (list[int]): indices des sub-structures ciblées (1-based)
        client_to_forget (str): ID du client à oublier
        log_file (str): chemin complet du fichier de logs
        
    Returns:
        dict[int, list[str]] : {sub_index: [clients_partageant_la_structure]}
    """
    if not os.path.exists(log_file):
        print(f"[Erreur] Fichier log introuvable : {log_file}")
        return {}

    ek_dict = defaultdict(list)
    current_cluster = []

    # Regex pour extraire les infos du client
    client_pattern = re.compile(
        r"Client\s+([0-9a-f]+),\s*Budget:\s*([\d.]+),\s*lk=\d+,\s*Sub-Indices:\s*(\d+)"
    )

    with open(log_file, "r") as f:
        for line in f:
            line = line.strip()
            # Début d'un cluster : on traite le cluster précédent
            if line.startswith("Cluster"):
                if current_cluster:
                    # Vérifier si client_to_forget est dans ce cluster
                    clusters_sub_index = defaultdict(list)
                    for cid, budget, sub_index in current_cluster:
                        clusters_sub_index[sub_index].append(cid)
                    for sub_index in SUB_WEEK:
                        if client_to_forget in clusters_sub_index.get(sub_index, []):
                            ek_dict[sub_index].extend(
                                [cid for cid in clusters_sub_index[sub_index] if cid != client_to_forget]
                            )
                current_cluster = []
            elif line.startswith("Client"):
                match = client_pattern.match(line)
                if match:
                    cid = match.group(1)
                    budget = float(match.group(2))
                    sub_index = int(match.group(3))
                    current_cluster.append((cid, budget, sub_index))

    # Traiter le dernier cluster
    if current_cluster:
        clusters_sub_index = defaultdict(list)
        for cid, budget, sub_index in current_cluster:
            clusters_sub_index[sub_index].append(cid)
        for sub_index in SUB_WEEK:
            if client_to_forget in clusters_sub_index.get(sub_index, []):
                ek_dict[sub_index].extend(
                    [cid for cid in clusters_sub_index[sub_index] if cid != client_to_forget]
                )

    return dict(ek_dict)


# 🔹 Exemple d'utilisation
SUB_WEEK = [0]
client_to_forget = "e05ecacb1105468a8ff29ed0f05ff86c"
log_file = "alldetails.txt"

result = Ek(SUB_WEEK, client_to_forget, log_file)
print(result)
