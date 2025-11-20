import matplotlib.pyplot as plt

# Exemple de données (remplace-les par tes vrais historiques)
# iid_ratio = 0
loss_0 = [2.2147, 4.4140, 2.3094, 2.3755, 2.4772, 2.4818, 2.3401, 2.4458, 2.3276, 2.3121, 2.1860, 2.2056, 2.2530, 2.2034, 2.2567]
acc_0  = [0.085, 0.0989, 0.0989, 0.0894, 0.1044, 0.1044, 0.1493, 0.1068, 0.13, 0.1688, 0.2251, 0.2938, 0.2295, 0.2218, 0.2174]

# iid_ratio = 0.2
loss_02 = [2.2721, 2.2495, 2.1359, 1.9542, 1.7001, 1.5223, 1.3870, 1.2873, 1.2325, 1.1502, 1.1614, 1.1271, 1.0793, 1.1137, 1.0845]
acc_02  = [0.0441, 0.2729, 0.3095, 0.4277, 0.4974, 0.5017, 0.5010, 0.5575, 0.5995, 0.6179, 0.5335, 0.5843, 0.6419, 0.69, 0.6884]

# iid_ratio = 1
loss_1 = [2.3088, 2.1948, 2.0945, 1.8077, 1.4828, 1.2876, 1.2024, 1.1032, 1.0015, 1.0378, 1.0565, 1.0452, 1.0082, 0.9643, 0.9461]
acc_1  = [0.0766, 0.3866, 0.4075, 0.4608, 0.5050, 0.5880, 0.6227, 0.6666, 0.7112, 0.7133, 0.718, 0.7173, 0.7368, 0.754, 0.7655]

rounds = list(range(1, 16))

plt.figure(figsize=(12, 6))

# --- Loss ---
plt.subplot(1, 2, 1)
plt.plot(rounds, loss_0, marker='o', label='Loss iid=0')
plt.plot(rounds, loss_02, marker='s', label='Loss iid=0.2')
plt.plot(rounds, loss_1, marker='^', label='Loss iid=1')
plt.title('Loss vs Rounds')
plt.xlabel('Rounds')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()

# --- Accuracy ---
plt.subplot(1, 2, 2)
plt.plot(rounds, acc_0, marker='o', label='Acc iid=0')
plt.plot(rounds, acc_02, marker='s', label='Acc iid=0.2')
plt.plot(rounds, acc_1, marker='^', label='Acc iid=1')
plt.title('Accuracy vs Rounds')
plt.xlabel('Rounds')
plt.ylabel('Accuracy')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
