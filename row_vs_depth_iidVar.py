import matplotlib.pyplot as plt

rounds = list(range(1, 16))

# --- Données Depth-wise ---
loss_dw_0 = [2.2435, 3.3178, 2.6037, 2.3456, 2.1803, 2.0586, 1.9078, 1.8607, 1.7084, 1.6575, 1.6840, 1.7027, 2.1570, 1.5519, 1.4439]
acc_dw_0  = [0.1316, 0.1023, 0.1325, 0.2092, 0.4111, 0.4560, 0.4545, 0.4198, 0.4548, 0.4530, 0.4567, 0.4468, 0.319, 0.4765, 0.519]

loss_dw_1 = [2.3114, 2.1049, 1.7103, 1.1864, 0.8630, 0.6879, 0.5877, 0.5238, 0.4789, 0.4455, 0.4208, 0.4016, 0.3873, 0.3740, 0.3637]
acc_dw_1  = [0.0925, 0.5784, 0.6791, 0.7465, 0.8040, 0.8346, 0.8547, 0.8655, 0.8746, 0.8790, 0.8844, 0.8882, 0.8925, 0.8962, 0.8981]

# --- Données Row-wise ---
loss_rw_0 = [2.2753, 2.4364, 2.4397, 2.5047, 2.6400, 2.7105, 2.7164, 2.8125, 2.7596, 2.7014, 2.8132, 2.5472, 2.5996, 2.6126, 2.7772]
acc_rw_0  = [0.0041, 0.0993, 0.1807, 0.1044, 0.0986, 0.0903, 0.0903, 0.0986, 0.0991, 0.0991, 0.0986, 0.0986, 0.1160, 0.1044, 0.0986]

loss_rw_1 = [2.2721, 2.2495, 2.1359, 1.9542, 1.7001, 1.5223, 1.3870, 1.2873, 1.2325, 1.1502, 1.1614, 1.1271, 1.0793, 1.1137, 1.0845]
acc_rw_1  = [0.0441, 0.2729, 0.3095, 0.4277, 0.4974, 0.5017, 0.5010, 0.5575, 0.5995, 0.6179, 0.5335, 0.5843, 0.6419, 0.69, 0.6884]

# --- Graphe Loss ---
plt.figure(figsize=(10,5))
plt.plot(rounds, loss_dw_0, color='red', label='Depth 0.0', linewidth=1.5)
plt.plot(rounds, loss_dw_1, color='red', linestyle='--', label='Depth 1.0', linewidth=1.5)
plt.plot(rounds, loss_rw_0, color='blue', label='Row 0.0', linewidth=1.5)
plt.plot(rounds, loss_rw_1, color='blue', linestyle='--', label='Row 1.0', linewidth=1.5)
plt.xlabel('Rounds')
plt.ylabel('Loss')
plt.title('Loss Depth-wise vs Row-wise')
plt.grid(True)
plt.legend()
plt.show()

# --- Graphe Accuracy ---
plt.figure(figsize=(10,5))
plt.plot(rounds, acc_dw_0, color='red', label='Depth 0.0', linewidth=1.5)
plt.plot(rounds, acc_dw_1, color='red', linestyle='--', label='Depth 1.0', linewidth=1.5)
plt.plot(rounds, acc_rw_0, color='blue', label='Row 0.0', linewidth=1.5)
plt.plot(rounds, acc_rw_1, color='blue', linestyle='--', label='Row 1.0', linewidth=1.5)
plt.xlabel('Rounds')
plt.ylabel('Accuracy')
plt.title('Accuracy Depth-wise vs Row-wise')
plt.grid(True)
plt.legend()
plt.show()
