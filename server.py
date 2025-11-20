import random
import time
import flwr as fl
import numpy as np
from scipy import io
import torch.nn as nn
import torch
from typing import List, Optional, Tuple, Dict
from collections import defaultdict
import os
import re
from unlearning import impact, infv2
from unlearning.forget_vector import compute_forget_vector
from unlearning.influence import influences
import wise 
import wiseVt

# Fonction simple pour clusteriser sans sklearn en 3 groupes
def cluster_clients_by_budget(budgets: List[float], all_clients: List[fl.server.client_proxy.ClientProxy]) -> Dict[int, List[fl.server.client_proxy.ClientProxy]]:
    clusters = {0: [], 1: [], 2: []}
    for client, b in zip(all_clients, budgets):
        if b < 0.33:
            clusters[0].append(client)
        elif b < 0.66:
            clusters[1].append(client)
        else:
            clusters[2].append(client)
    return clusters
def clusters_to_save(budgets: List[float], all_clients: List[fl.server.client_proxy.ClientProxy]) -> Dict[int, List[tuple]]:
    clusters = {0: [], 1: [], 2: []}
    for client, b in zip(all_clients, budgets):
        if b < 0.33:
            clusters[0].append((client,b))
        elif b < 0.66:
            clusters[1].append((client,b))
        else:
            clusters[2].append((client,b))
    return clusters

# Exemple de paramètres initiaux (liste de numpy arrays)
def get_initial_parameters() -> fl.common.Parameters:
    model = SimpleModel()
    # Convertir tous les poids en ndarrays
    weights = [param.detach().numpy() for param in model.state_dict().values()]
    return fl.common.ndarrays_to_parameters(weights)





import re

import re

'''def Ek(SUB_WEEK, client_to_forget, log_file):
    """
    Calcule le dictionnaire Ek pour les sous-structures à oublier.
    
    Args:
        SUB_WEEK (list): indices des sous-structures à oublier (0-based)
        client_to_forget (str): id du client à oublier
        log_file (str): chemin du fichier log contenant l'historique des clusters

    Returns:
        dict: {sub_index: [client_ids]}
    """
    import re
    from collections import defaultdict

    # Lire le log complet
    with open(log_file, "r") as f:
        log_lines = f.readlines()

    ek_dict = defaultdict(list)
    
    # Convertir les indices SUB_WEEK en 1-based
    target_sub_indices = [i + 1 for i in SUB_WEEK]

    # Regex pour extraire les rounds, clusters, clients et sub-index
    cluster_pattern = re.compile(r"=== Round (\d+) ===")
    client_pattern = re.compile(r"Client (\w+), .*Sub-Indices: (\d+)")

    current_round = None
    clusters_clients = []

    for line in log_lines:
        round_match = cluster_pattern.search(line)
        client_match = client_pattern.search(line)

        if round_match:
            # On change de round
            current_round = int(round_match.group(1))
            clusters_clients = []

        if client_match:
            cid = client_match.group(1)
            sub = int(client_match.group(2))
            clusters_clients.append((cid, sub))

            # Pour chaque target_sub_index à oublier
            for target in target_sub_indices:
                # Si le client_to_forget est dans ce round/cluster avec le sub_index cible
                if cid == client_to_forget and sub == target:
                    # Ajouter tous les autres clients du cluster avec sub >= target
                    for other_cid, other_sub in clusters_clients:
                        if other_cid != client_to_forget and other_sub >= target:
                            if other_cid not in ek_dict[target-1]:
                                ek_dict[target-1].append(other_cid)

    return dict(ek_dict)'''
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



def split_model_into_substructures(ndarrays: List[np.ndarray], num_parts: int):
    part_size = len(ndarrays) // num_parts
    substructures = []

    for i in range(num_parts):
        start = i * part_size
        end = len(ndarrays) if i == num_parts - 1 else (i + 1) * part_size
        substructures.append(ndarrays[start:end])
    return substructures

def PassiveUnlearning(Ek_dict: dict, log_clusters: dict) -> dict:
    """
    Filtre log_clusters pour ne conserver que les clients mentionnés dans Ek_dict,
    et retourne un dict {sub_index: [(cluster_id, [(client_proxy, budget=1)])]}
    
    Args:
        Ek_dict (dict): {sub_index: [client_ids]}
        log_clusters (dict): {cluster_id: [(client_proxy, budget)]}
    
    Returns:
        dict: {sub_index: [(cluster_id, [(client_proxy, 1)])]}
    """
    Ek_nv = {sub_idx: [] for sub_idx in Ek_dict.keys()}
    
    for sub_idx, client_ids in Ek_dict.items():
        for cluster_id, clients in log_clusters.items():
            # Filtrer les clients de ce cluster qui sont dans Ek_dict[sub_idx]
            filtered_clients = []
            for client_tuple in clients:
                client_proxy = client_tuple[0]
                if client_proxy.cid in client_ids:
                    filtered_clients.append((client_proxy, 1))  # budget = 1
            if filtered_clients:
                Ek_nv[sub_idx].append((cluster_id, filtered_clients))
    
    return Ek_nv


NUM_SUBSTRUCTURES = 2
UNLEARN_ROUND=7
Ek_clients={}
unlearn_threshold = 0.9  # Seuil pour considérer une influence comme faible
CLIENT_TO_UNLEARN= ""
CLIENT_TO_UNLEARN_Proxy= None  # Client à désapprendre""
SUB_WEEK=[] # Nombre de sous-structures à créer
class SimpleModel(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(784, 256),  # Layer 0
            nn.ReLU(),            # Layer 1
            nn.Linear(256, 128),  # Layer 2
            nn.ReLU(),            # Layer 3
            nn.Linear(128, 10)    # Layer 4
        )
class CustomStepStrategy(fl.server.strategy.FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prev_global_params = None  # stocke les paramètres globaux du round précédent

    def configure_fit(
        self,
        server_round: int,
        parameters: fl.common.Parameters,
        client_manager: fl.server.client_manager.ClientManager,
    ) -> List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitIns]]:
        all_clients = list(client_manager.all().values())
        if not all_clients:
            print("[Warning] Aucun client disponible pour ce round.")
            return []
        global CLIENT_TO_UNLEARN, SUB_WEEK, unlearn_threshold , Ek_clients, CLIENT_TO_UNLEARN_Proxy
        # Générer budgets aléatoires [0,1]
        budgets = [random.random() for _ in all_clients]
        print(f"[Round {server_round}] Budgets générés : {budgets}")
        # Clustering
        clusters = cluster_clients_by_budget(budgets, all_clients)
        #hadhouma clusters besh n7otouhom fi el file for unlearning 
        log_clusters = clusters_to_save(budgets, all_clients)
        #print(f"Taille des paramètres : {len(parameters)}")
        print(f"\n[Round {server_round}] Budgets clients :")
        
        
        #here for calling LK dict 
        LK_dict = wise.Num_Basic_Models_for_Cluster(log_clusters)
        print("Nombre de sous-structures par cluster (Lk) :", LK_dict)
        #now we need to partition the model into basic model-substructures for each groupe
        
        assignments = []
        for cluster_id, clients  in log_clusters.items():
            if LK_dict[cluster_id]==0:
                continue  # Éviter la division par zéro
           
            assignments.extend(wiseVt.assign_substructures_to_clients(parameters, clients,LK_dict[cluster_id],int(cluster_id),server_round=server_round, unlearn_round=UNLEARN_ROUND))
        


        

        # Regrouper tous les clients non vides pour entraînement (ou sélection par cluster ici)
        selected_clients = []
        for cluster_clients in clusters.values():
            if cluster_clients:
                selected_clients.extend(cluster_clients)

        if not selected_clients:
            print("[Warning] Aucun client sélectionné après clustering.")
            return []
        # fy clusters 3anna tous les clients per cluster 
        # Préparer FitIns lenna besh ysir el identifications de ai selon le budget , on prend chaque cluster on selectionne w pour cluster i , on devisie w en des aj puis en les envioue selon fitns(params**)
        fit_instructions: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitIns]] = []
        print("paramssssssssssssssssssssssssssssssssssssssssssssssssssssssss")
        

        weights = fl.common.parameters_to_ndarrays(parameters)
        print(f"[DEBUG] Round weights: {[w.shape for w in weights]}")

        
        print(f"client id {all_clients[0].cid}")
        print("budgets", len(budgets))
        substructures = split_model_into_substructures(weights, NUM_SUBSTRUCTURES)
        print(f"[DEBUG] Nombre total de sous-structures générées : {len(substructures)}")
        print(f"[DEBUG] Exemple de forme des tenseurs dans le bloc 0 : {[t.shape for t in substructures[0]]}")
        if (server_round == UNLEARN_ROUND):
                    print("sssssppet")
                    print("Unlearning round reached, computing forget vector...")
                    CLIENT_TO_UNLEARN_Proxy = all_clients[0]
                    CLIENT_TO_UNLEARN = all_clients[0].cid
                    influential_indices, a= compute_forget_vector(CLIENT_TO_UNLEARN,"logs/alldetails.txt", 2)
                    print("forget vector", a)
                    print(f"Influential indices for client {all_clients[0].cid}: {influential_indices}")
                    #it s blind confioguration so we need more other informations ===> 7ajti bel fki
                    fki = impact.influences(CLIENT_TO_UNLEARN, "logs/alldetails.txt", influential_indices)
                    print(f"Influence vector for client {all_clients[0].cid}: {fki}")
                    threshold = np.mean(list(fki.values()))
                    weakly_influenced = [i for i in influential_indices if fki[i] <= threshold]
                    SUB_WEEK=weakly_influenced
                    #CLIENT_TO_UNLEARN = all_clients[0].cid
                    print(f"Client {CLIENT_TO_UNLEARN} will unlearn substructures: {SUB_WEEK}")
                    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
                    Ek_clients=Ek(SUB_WEEK, CLIENT_TO_UNLEARN, "logs/alldetails.txt") 
                    print("Ek clients:", Ek_clients)
                    with open("logs/Soustrecture.txt", "a") as f:
                     f.write(f"Round {server_round} -   Wforgot: {SUB_WEEK}, Client to unlearn: {CLIENT_TO_UNLEARN} , chfamma_cloionet: {Ek_clients}, fk : {fki} ,")
        if server_round >= UNLEARN_ROUND:
         Ek_nv = PassiveUnlearning(Ek_clients, log_clusters)
         

     
          
         assignments = []
         
         for sub_idx, cluster_list in Ek_nv.items():
            for cluster_id, clients in cluster_list:
            # Juste on va jouer sur assignments 
             assignments.extend(
                wiseVt.assign_substructures_to_clients(
                    parameters, clients, 2, int(cluster_id),nb_slices=sub_idx+1,server_round=server_round, unlearn_round=UNLEARN_ROUND
                )
            )
         print(("asslema"))
         print("client to unlearn", CLIENT_TO_UNLEARN_Proxy.cid)
         assignments.extend(
                wiseVt.assign_substructures_to_clients(
                    parameters,
                    [(CLIENT_TO_UNLEARN_Proxy, 1.0)],
                    1,
                    int(cluster_id),
                    nb_slices=1,
                    server_round=server_round,
                    unlearn_round=UNLEARN_ROUND,
                    amclient_to_forgot=CLIENT_TO_UNLEARN
                )
            )
        
        final_add=assignments[-1] 
        print("final add", final_add["instruct"])  
        print(len(assignments))  
        print(f"[Passive Unlearning] Assignments reconstruits pour round {server_round}")
        

        for paq in assignments:
             client_proxy = paq["cid"]
             print("hardivorf")
             print(type(client_proxy))
             sub_models = paq["parameters"] 
             print(">>>> type envoyé à FitIns:", type(sub_models))
             print(">>>> est-ce bien Parameters?", isinstance(sub_models, fl.common.Parameters))
             # Si c’est un fl.common.Parameters
             if isinstance(sub_models, fl.common.Parameters):
              arrays = fl.common.parameters_to_ndarrays(sub_models)
              for i, arr in enumerate(arrays[:3]):
               print(f"Layer {i} shape: {arr.shape}, type: {type(arr)}")

# Si c’est déjà une liste de sous-modèles (chaque sous-modèle = list de tensors)
             elif isinstance(sub_models, list):
                    for i, sub_model in enumerate(sub_models[:3]):
                     shapes = [t.shape for t in sub_model]
                     print(f"Sub-model {i} layer shapes: {shapes}")
             print("hafsiadimos") 
             print(type(sub_models)) # liste de sous-modèles, chaque sous-modèle est liste de tensors
             instructions = paq["instruct"]
             if (server_round >= UNLEARN_ROUND):
                 print("fotna")
             if(client_proxy.cid == CLIENT_TO_UNLEARN):
                 print(f"Hooollyyhollly")
                 print(instructions)
                 
            # instructions["sub_slices"]=1
             #instructions["lk"]=1   # dict avec indices, budget, etc.
             fit_ins = fl.common.FitIns(parameters=sub_models, config=instructions)
             fit_instructions.append((client_proxy, fit_ins))
    # Sérialiser chaque tensor en bytes
           

    # Créer FitIns
             

    # Ajouter à la liste pour Flower
             
        ''''for cluster_id, cluster_clients in clusters.items():
             if not cluster_clients:
                continue

             num_clients = len(cluster_clients)
             client_shares = []
             print("***************************************************")
            # Calcul du nombre de sous-structures que chaque client peut gérer
             for i, client in enumerate(cluster_clients):
                 budget = budgets[all_clients.index(client)]
                 share = max(1, int((1 - budget) * NUM_SUBSTRUCTURES))  # au moins 1 bloc
                 client_shares.append((client, share))

        # Répartition des blocs entre clients (sans chevauchement)
             
            
   
                 if client.cid == CLIENT_TO_UNLEARN :
                     print(f"client is {client.cid} and round is {server_round} ")
                     print("OOOOOOOOORRRRAAAABOLUSSSS ")      
                     config = {
    "cluster_id": cluster_id,
    "sub_indices": ",".join(["0"]),
     "unlearn": True  # Indiquer que ce client doit désapprendre
                        }
                     fit_instructions.append((client, fl.common.FitIns(parameters, config)))

                     continue 
                 
                 if current_idx >= NUM_SUBSTRUCTURES:
                   break  # plus rien à attribuer

                 end_idx = min(current_idx + share, NUM_SUBSTRUCTURES)
                 config = {
   "cluster_id": cluster_id,
    "sub_indices": ",".join(map(str, list(range(current_idx, end_idx))))

}               
                 print("ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ")
                 print(config) #lenna ba3ed el round 5 besh n7otou les sub indices weakly influenced llkol el clients
                 if server_round >=UNLEARN_ROUND :
                      

                     list_indices = []
                     for sub_idx, client_list in Ek_clients.items():
                        if client.cid in client_list:
                            list_indices.append(sub_idx)
                     config = {
    "cluster_id": cluster_id,
    "sub_indices": ",".join(str(n) for n in list_indices)

}                     
                 
               
                  # sehla lehna nbaddel fel config : false var , idha ken false donc rajja3 param dans fit clients els kammel w hakka ykoun impliquer fel round mais ma 3mal 7atta inf 3am modele .    
                 
                 fit_instructions.append((client, fl.common.FitIns(parameters, config)))
                 for nodes in log_clusters.values():
                     for i in range(len(nodes)):
                            node_client, budget = nodes[i][0], nodes[i][1]
                            if node_client.cid == client.cid:
                # Remplacer le tuple (client, budget) par un triplet (client, budget, sub_indices)
                             nodes[i] = (node_client, budget, config["sub_indices"])
                             break  # une fois trouvé, inutile de continuer
                             
                 print("cluster log",log_clusters)     
                             
                             
                     
            # Fusionner les blocs attribués à ce client
                 
                # print(f"Client {client.cid} - Cluster {cluster_id} : {len(assigned_blocks)} blocs attribués")

                # print(config)
                 
                 current_idx = end_idx
        #print(f"[DEBUG] Nombre total de clients sélectionnés pour fit: {len(fit_instructions)}")
       
# Chemin du fichier de log (crée un dossier 'logs' si besoin)'''
        os.makedirs("logs", exist_ok=True)
        log_file_path = "logs/cluster_log.txt"

        with open(log_file_path, "a") as f:
          f.write(f"\n=== Round {server_round} ===\n")
          for a in assignments:
            cid = a["cid"].cid if hasattr(a["cid"], "cid") else str(a["cid"])
            budget = a["instruct"]["budget"]
            num_slices = a["instruct"]["num_slices"]
            lk = a["instruct"]["lk"]
            f.write(f"Client {cid}, Budget: {budget:.2f}, LK={lk}, NumSlices={num_slices}\n")
        print(f"[DEBUG] Nombre total d'instructions de fit créées : {len(fit_instructions)} pendant le round {server_round}")
        return fit_instructions
   # The following block is commented out because it is unused and causes indentation errors.
   # def configure_fit(
   #     self,
   #     server_round: int,
   #     parameters: fl.common.Parameters,
   #     client_manager: fl.server.client_manager.ClientManager,
   # ) -> List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitIns]]:
   #
   #     # Récupérer tous les clients connectés
   #     all_clients = list(client_manager.all().values())
   #
   #     # Configuration simple pour chaque client
   #     fit_config = {
   #         "round": server_round,
   #         "epochs": 1,
   #     }
   #
   #     # Créer une liste d'instructions de fit pour tous les clients
   #     fit_instructions: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitIns]] = []
   #     for client in all_clients:
   #         ins = fl.common.FitIns(parameters, fit_config)
   #         fit_instructions.append((client, ins))
   #
   #     return fit_instructions
# Exemple : forme des poids du modèle global (PyTorch/Keras -> à adapter selon ton modèle réel)
    GLOBAL_MODEL_SHAPE_LIST = [
    (784, 128),
    (128,),
    (128, 64),
    (64,),
    (64, 10),
    (10,)
]


    '''def aggregate_fit(self, server_round, results, failures):
        print("d5alnaaaaaaaaaaaaaaaaaaaa ll agggggggg")
        if not results:
            return None, {}

        clusters_results = {}
        print(f"Clients reçus : {len(results)}")

    # Regroupement par cluster
        for _, fit_res in results:
            sub_indices = fit_res.metrics.get("sub_indices")
            cluster_id = fit_res.metrics.get("cluster_id")
            weights =fit_res.parameters
            
            if cluster_id not in clusters_results:
             clusters_results[cluster_id] = []
            clusters_results[cluster_id].append((weights, fit_res.num_examples, sub_indices))

    # Agrégation par cluster (moyenne pondérée)
        aggregated_clusters = {}
        cluster_sizes = {}

        for cluster_id, cluster_data in clusters_results.items():
        # Initialiser la somme pondérée des poids du cluster
            weighted_sum = [np.zeros_like(w) for w in cluster_data[0][0]]
            total_examples = 0

            for weights, num_examples, _ in cluster_data:
                for i, w in enumerate(weights):
                 weighted_sum[i] += w * num_examples
                 total_examples += num_examples

        # Calcul de la moyenne pondérée
        averaged_weights = [w / total_examples for w in weighted_sum]
        aggregated_clusters[cluster_id] = averaged_weights
        cluster_sizes[cluster_id] = total_examples
        #el fatla lenna ; dict (id , list[poids])
        #men hna el modification  
    # Agrégation globale : moyenne pondérée des clusters selon leur taille
        total_examples_global = sum(cluster_sizes.values())
        global_weight_sum = [np.zeros_like(w) for w in aggregated_clusters[next(iter(aggregated_clusters))]]

        for cluster_id, cluster_weights in aggregated_clusters.items():
           cluster_weight = cluster_sizes[cluster_id] / total_examples_global
           for i, w in enumerate(cluster_weights):
             global_weight_sum[i] += w * cluster_weight

        aggregated_parameters = fl.common.ndarrays_to_parameters(global_weight_sum)
        #el probleme lehna : donc n7ot les result [i][1].parameters fy cluster z  
        return aggregated_parameters, {}'''
    
    # Aggregation standard FedAvg
    '''def aggregate_fit(self, server_round, results, failures):

    # Appeler directement l’agrégation FedAvg standard
        aggregated_parameters, metrics = fl.server.strategy.FedAvg.aggregate_fit(self=self,server_round=server_round, results=results, failures=failures)
        return aggregated_parameters, metrics'''
    import os
    import numpy as np
    import flwr as fl

    def aggregate_fit(self, server_round, results, failures):
    # === 1. Agrégation globale (FedAvg standard)
        aggregated_parameters, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        # === 2. Partitionner résultats par cluster
        clusters_results = {}
        for client, fit_res in results:
            cluster_id = fit_res.metrics.get("cluster_id", "unknown")
            print("asss : iof")
            print(cluster_id)
            if cluster_id not in clusters_results:
                clusters_results[cluster_id] = []
            clusters_results[cluster_id].append((client, fit_res))

        # === 3. Logging
        os.makedirs("logs", exist_ok=True)
        log_file_path = "logs/alldetails.txt"

        with open(log_file_path, "a") as f:
            f.write(f"\n=== Round {server_round} ===\n")

            for cluster_id, client_results in clusters_results.items():
                # Agrégation spécifique au cluster
                cluster_params, _ = super().aggregate_fit(
                    server_round, client_results, failures=[]
                )

                # Calcul cos-sim avec global précédent (si existe)
                cluster_ndarrays = fl.common.parameters_to_ndarrays(cluster_params)
                cos_sim = -1.0
                if self.prev_global_params is not None:
                    try:
                        prev_ndarrays = fl.common.parameters_to_ndarrays(self.prev_global_params)
                        vec_cluster = np.concatenate([p.flatten() for p in cluster_ndarrays])
                        vec_prev_global = np.concatenate(
                            [p.flatten() for p in prev_ndarrays]
                        )
                        cos_sim = np.dot(vec_cluster, vec_prev_global) / (
                            np.linalg.norm(vec_cluster) * np.linalg.norm(vec_prev_global) + 1e-12
                        )
                    except Exception as e:
                         print(f"[WARN] Erreur calcul cos-sim: {e}")
      
                         cos_sim = -1.0  # sécurité
  
                # Log du cluster
                f.write(f"Cluster {cluster_id}: cos={cos_sim:.4f}\n")
                for client, fit_res in client_results:
                    cid = client.cid
                    budget = fit_res.metrics.get("budget", 0.0)
                    subs = fit_res.metrics.get("num_slices", "N/A")
                    lk = fit_res.metrics.get("lk", "N/A")
                    f.write(
                        f"  Client {cid}, Budget: {budget:.2f}, lk={lk}, Sub-Indices: {subs-1}\n"
                    )

        # === 4. Mise à jour du global pour le prochain round
        self.prev_global_params = aggregated_parameters

        # === 5. Retour normal
        return aggregated_parameters, metrics


    def aggregate_evaluate(self, server_round, results, failures):
      if not results:
          return None, {}

      total_examples = 0
      weighted_loss_sum = 0.0
      weighted_accuracy_sum = 0.0
      print(f"actvated evaluation: {len(results)}")

      for id, evaluate_res in results:
        num_examples = evaluate_res.num_examples
        metrics = evaluate_res.metrics
        with open("logs/all_eval_log.txt", "a") as f:
                    f.write(f"client is : {id.cid} - Round {server_round} - Loss: {evaluate_res.loss:.4f}, "
                            f"Accuracy: {metrics.get('accuracy',0):.4f}\n")
        if id.cid == CLIENT_TO_UNLEARN:
                with open("logs/first_client_eval.txt", "a") as f:
                    f.write(f"Round {server_round} - Loss: {evaluate_res.loss:.4f}, "
                            f"Accuracy: {metrics.get('accuracy',0):.4f}\n")
                    continue
        loss = evaluate_res.loss
        print("el loss heyya ", loss)
        accuracy = metrics.get("accuracy", 0.0)

        weighted_loss_sum += loss * num_examples
        weighted_accuracy_sum += accuracy * num_examples
        total_examples += num_examples
      print("total examples", total_examples)
      print("weighted loss sum", weighted_loss_sum)
      avg_loss = weighted_loss_sum / total_examples
      avg_accuracy = weighted_accuracy_sum / total_examples

    # Tu peux retourner la loss globale et les métriques agrégées
      return avg_loss, {"accuracy": avg_accuracy}




    

    

   
if __name__ == "__main__":
    initial_parameters = get_initial_parameters()
    weights = fl.common.parameters_to_ndarrays(initial_parameters)  
    print(f"Taille des paramètres : {len(weights)}")
    # 🔸 Afficher un exemple de poids initiaux
    


    strategy = CustomStepStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=1,
        min_evaluate_clients=1,
        min_available_clients=1,
        initial_parameters=initial_parameters,
    )
        
  
    print("Démarrage du serveur Flower avec stratégie personnalisée...")
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=15),
        strategy=strategy,
    )
