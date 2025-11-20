import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D


def parse_log_to_dataframe(log_file_path: str):
    rounds, clients, budgets, lks, numslices = [], [], [], [], []

    with open(log_file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Découper le log par round
    rounds_split = re.split(r"=== Round (\d+) ===", content)

    for i in range(1, len(rounds_split), 2):
        round_num = int(rounds_split[i])
        round_content = rounds_split[i + 1]

        # Trouver toutes les lignes "Client ..."
        client_matches = re.findall(
            r"Client ([0-9a-f]+), Budget: ([0-9.]+), LK=(\d+), NumSlices=(\d+)",
            round_content,
        )

        for cid, budget, lk, nums in client_matches:
            rounds.append(round_num)
            clients.append(cid)
            budgets.append(float(budget))
            lks.append(int(lk))
            numslices.append(int(nums))

    df = pd.DataFrame({
        "Round": rounds,
        "ClientID": clients,
        "Budget": budgets,
        "LK": lks,
        "NumSlices": numslices,
    })

    return df


def plot_clients_3d(df: pd.DataFrame):
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Une couleur unique par client
    unique_clients = sorted(df["ClientID"].unique())
    cmap = plt.cm.get_cmap("tab20", len(unique_clients))  # palette stable
    client_colors = {cid: cmap(i) for i, cid in enumerate(unique_clients)}

    for _, row in df.iterrows():
        r = row["Round"]
        c = unique_clients.index(row["ClientID"])
        n = row["NumSlices"]
        color = client_colors[row["ClientID"]]
        ax.bar3d(r, c, 0, dx=0.7, dy=0.7, dz=n, color=color, alpha=0.9)

    ax.set_xlabel("Round", labelpad=10)
    ax.set_ylabel("Client ID", labelpad=10)
    ax.set_zlabel("NumSlices", labelpad=10)
    ax.set_title("Clients Participation over rounds ", fontsize=13)

    ax.set_yticks(range(len(unique_clients)))
    ax.set_yticklabels(unique_clients, fontsize=7)
    ax.set_xticks(sorted(df["Round"].unique()))
    plt.tight_layout()
    plt.show()


# === Exemple d’utilisation ===
df = parse_log_to_dataframe(r"logs\cluster_log.txt")
print(df.head())
plot_clients_3d(df)
