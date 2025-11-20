# FedStepPerStep — flower_cluster

Brief
-----
Projet d'expérimentation en apprentissage fédéré (Flower) avec prise en charge d'unlearning orienté par client (forgetting / orientation).  
But : étudier comment orienter/adapter des sous‑poids envoyés par le serveur vers un client ciblé puis effectuer un "forget" contrôlé.

Arborescence clé
----------------
- client.py — client Flower (BudgetClient). Chargement des données, injection de sous‑poids, entraînement local, procédures d'unlearning / orientation.
- server.py — stratégie serveur (CustomStepStrategy) et logique d'agrégation / calcul d'influence (Ek, fki).
- unlearning/ — code pour calcul du vecteur d'oubli / indices influents.
- logs/ — fichiers de logs (ex. all_eval_log.txt, first_client_eval.txt, alldetails.txt).
- models/ (éventuel) — modèles ou checkpoints.
- README.md — ce fichier.

Dépendances
-----------
- Python 3.8+ (testé ici sur Windows)
- PyTorch
- Flower (flwr)
- torchvision, numpy
- autres imports : sympy (optionel), wiseVt (local)

Instalation (Windows)
---------------------
1. Créer et activer un environnement virtuel:
    ```
    python -m venv .venv
    .venv\Scripts\activate
    ```
2. Installer dépendances:
    ```
    pip install torch torchvision flwr numpy sympy
    ```

Exécution
---------
- Lancer le serveur (ex. depuis le dossier du projet) :
    ```
    python server.py
    ```
- Lancer des clients (exemple avec client id 0 et 4 clients) — ouvrir autant de terminaux que de clients:
    ```
    python client.py --client_id 0 --num_clients 4
    python client.py --client_id 1 --num_clients 4
    ...
    ```

Flux principal (résumé)
-----------------------
1. Le serveur calcule des sous‑poids / sous‑structures (slices) et envoie à chaque client un ensemble de `parameters` décrivant ses sous‑poids.
2. Côté client (`BudgetClient.fit`):
   - Vérifie et injecte les sous‑poids dans le modèle complet (fonction `inject_subweights`).
   - Applique un masque pour n'activer qu'une partie du réseau (`adapt_one_shot`).
   - Effectue un entraînement local sur les données locales.
   - Optionnel — phase d'unlearning : si ce client doit "oublier", le serveur envoie une consigne et le client peut exécuter une boucle d'orientation courte (inject → 1 epoch → orienter les paramètres vers le client cible).
   - Retourne les poids mis à jour et des métadonnées.

Fonctions utiles (diagnostic & robustesse)
------------------------------------------
- `test_subweights_fit(model, sub_weights, lk, num_slices)` — vérifie que les blocs reçus correspondent aux attentes (shape).
- `get_weights(model)` / `set_weights(model, weights)` — conversion entre model.parameters() et listes numpy.
- `orient_par1_toward_model(par1, model, x, mode)` — oriente `par1` vers les vecteurs extraits de `model` puis reconstruit une liste ayant les mêmes shapes que `par1`.
- `ensure_same_shapes(ref_params, cand_params)` / `reconcile_params` — garantit que une liste candidate a la même longueur et shapes que la référence (utile après opérations d'orientation).
- `inject_subweights(model, sub_weights, LK, num_slices)` — injection sécurisée avec protections contre mismatches.

Conseils debug (mismatches / stagnation)
----------------------------------------
- Toujours appeler `test_subweights_fit` juste après réception des `parameters` pour afficher shapes attendues et reçues.
- Si `IndexError: list index out of range` => sub_weights plus court que le nombre de couches attendues ; imprimez les shapes envoyées côté serveur.
- Si métriques stagnent :
  - Vérifier que DataLoader local contient des exemples (len > 0).
  - Vérifier que les hooks/masques n'annulent pas les gradients (ajoutez prints de norme de gradient dans `train()`).
  - Vérifier lr / optimizer et que `epochs>0`.
  - Vérifier que le serveur agrège et met à jour réellement le modèle global (log des checksums).
- Pour l'orientation : après chaque étape d'orientation, exécuter `ensure_same_shapes(parameters, oriented_params)` avant `inject_subweights` pour éviter IndexError.

Format attendu des paramètres
----------------------------
- Le code attend généralement `parameters` sous forme de liste de numpy arrays (poids, biais intercalés selon le format). Flower fournit `fl.common.Parameters` → convertir via `fl.common.parameters_to_ndarrays`.
- Vérifier si le serveur envoie poids+biais séparés ou seulement poids ; adapter la logique d'injection (skip 1D ou consommer biais séparément).

Problèmes connus
---------------
- Mismatches shape fréquent lors de concat / flatten / réagencement des paramètres à la source (serveur). Ajouter logs côté serveur listant shapes avant envoi.
- Hooks pour masquer gradients peuvent empêcher tout apprentissage si mal appliqués.
- Orientations naives peuvent raccourcir/altérer la liste de paramètres — utiliser `ensure_same_shapes` ou fonctions de reconciliation.

Contribuer
----------
- Ajouter tests unitaires pour `inject_subweights`, `orient_par1_toward_model`, `ensure_same_shapes`.
- Centraliser conversion Parameters ↔ ndarrays dans une utilité commune.
- Ajouter exemples de scénario unlearning dans `examples/` avec scripts pour reproduire.

Contacter / Logs
----------------
- Consulter `logs/` pour traces d'exécution.
- Ajouter prints `[DEBUG]`/`[WARN]` aux fonctions d'orientation / injection pour traçage.

Licence
-------
Projet éducatif / expérimental — adapter selon usage.
