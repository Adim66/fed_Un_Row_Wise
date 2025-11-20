import matplotlib.pyplot as plt

# ==========================
# Données (Loss et Accuracy)
# ==========================
rounds = list(range(1, 16))

# Loss values per round
# Loss values per round
# Loss values per round
loss = [
    2.3240089416503906,
    2.2646196126937865,
    2.200265645980835,
    2.079926061630249,
    1.8726865530014039,
    1.6701732873916626,
    1.522169166141086,
    1.4055451154708862,
    1.3216395643022325,
    1.2614630725648668,
    1.217533164554172,
    1.1846994823879666,
    1.1595750252405803,
    1.1400301456451416,
    1.1244770818286471,
]

# Accuracy values per round
accuracy = [
    0.06166666666666667,
    0.32975,
    0.44025,
    0.4439166666666667,
    0.45025,
    0.46725,
    0.48833333333333334,
    0.5158333333333334,
    0.5406481481481481,
    0.5615740740740741,
    0.5756481481481481,
    0.59,
    0.5992592592592593,
    0.6038888888888889,
    0.6106481481481482,
]




# ==========================
# Graphe combiné
# ==========================
fig, ax1 = plt.subplots(figsize=(10, 6))

# Courbe du Loss
color = 'tab:red'
ax1.set_xlabel("Rounds")
ax1.set_ylabel("Loss", color=color)
ax1.plot(rounds, loss, marker='o', color=color, label="Loss")
ax1.tick_params(axis='y', labelcolor=color)

# Deuxième axe Y pour Accuracy
ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel("Accuracy", color=color)
ax2.plot(rounds, accuracy, marker='x', color=color, label="Accuracy")
ax2.tick_params(axis='y', labelcolor=color)

# Titre et légende combinée
fig.suptitle("Loss & Accuracy over Rounds (Federated Unlearning)")
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc="center right")

plt.grid(True)
plt.show()
