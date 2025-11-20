import re
import pandas as pd
import matplotlib.pyplot as plt

log_text = """client is : d616a1ee973043ec8362b5f32a21af6c - Round 1 - Loss: 2.3019, Accuracy: 0.1000
client is : d616a1ee973043ec8362b5f32a21af6c - Round 2 - Loss: 2.0554, Accuracy: 0.5300
client is : ae707f56a982411491b217763cd7dd78 - Round 2 - Loss: 2.0723, Accuracy: 0.5158
client is : 341c737ca77144b6a3183f21dddb4813 - Round 2 - Loss: 2.0598, Accuracy: 0.5267
client is : e232765bc24b409bae72d510b4828044 - Round 2 - Loss: 2.0649, Accuracy: 0.5350
client is : e4de7dd280104ce28d27917150948d31 - Round 2 - Loss: 2.0663, Accuracy: 0.5183
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 2 - Loss: 2.0571, Accuracy: 0.5250
client is : 44b3669c7a234a5888238f96af0a5b72 - Round 2 - Loss: 2.0599, Accuracy: 0.5333
client is : 6728fac5b8b241d9ae91caeddaca1c26 - Round 2 - Loss: 2.0656, Accuracy: 0.5275
client is : 8127f511857a43088bb8bde71b16e222 - Round 2 - Loss: 2.0635, Accuracy: 0.5150
client is : 2deb4b8abf454d5f9fdb1dc774ace4ec - Round 2 - Loss: 2.0695, Accuracy: 0.5183
client is : e232765bc24b409bae72d510b4828044 - Round 3 - Loss: 1.5957, Accuracy: 0.7442
client is : ae707f56a982411491b217763cd7dd78 - Round 3 - Loss: 1.6116, Accuracy: 0.7275
client is : e4de7dd280104ce28d27917150948d31 - Round 3 - Loss: 1.5986, Accuracy: 0.7342
client is : d616a1ee973043ec8362b5f32a21af6c - Round 3 - Loss: 1.5762, Accuracy: 0.7508
client is : 6728fac5b8b241d9ae91caeddaca1c26 - Round 3 - Loss: 1.6032, Accuracy: 0.7342
client is : 8127f511857a43088bb8bde71b16e222 - Round 3 - Loss: 1.5953, Accuracy: 0.7383
client is : 44b3669c7a234a5888238f96af0a5b72 - Round 3 - Loss: 1.5919, Accuracy: 0.7325
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 3 - Loss: 1.5784, Accuracy: 0.7433
client is : 341c737ca77144b6a3183f21dddb4813 - Round 3 - Loss: 1.5876, Accuracy: 0.7408
client is : 2deb4b8abf454d5f9fdb1dc774ace4ec - Round 3 - Loss: 1.6131, Accuracy: 0.7258
client is : d616a1ee973043ec8362b5f32a21af6c - Round 4 - Loss: 1.0986, Accuracy: 0.8108
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 4 - Loss: 1.0889, Accuracy: 0.8017
client is : 341c737ca77144b6a3183f21dddb4813 - Round 4 - Loss: 1.1025, Accuracy: 0.8200
client is : e4de7dd280104ce28d27917150948d31 - Round 4 - Loss: 1.1223, Accuracy: 0.8050
client is : e232765bc24b409bae72d510b4828044 - Round 4 - Loss: 1.1156, Accuracy: 0.7992
client is : 6728fac5b8b241d9ae91caeddaca1c26 - Round 4 - Loss: 1.1275, Accuracy: 0.7925
client is : 44b3669c7a234a5888238f96af0a5b72 - Round 4 - Loss: 1.1136, Accuracy: 0.7967
client is : 2deb4b8abf454d5f9fdb1dc774ace4ec - Round 4 - Loss: 1.1398, Accuracy: 0.7883
client is : 8127f511857a43088bb8bde71b16e222 - Round 4 - Loss: 1.1159, Accuracy: 0.8133
client is : ae707f56a982411491b217763cd7dd78 - Round 4 - Loss: 1.1376, Accuracy: 0.7883
client is : 44b3669c7a234a5888238f96af0a5b72 - Round 5 - Loss: 0.8873, Accuracy: 0.8350
client is : e232765bc24b409bae72d510b4828044 - Round 5 - Loss: 0.8894, Accuracy: 0.8367
client is : 8127f511857a43088bb8bde71b16e222 - Round 5 - Loss: 0.8858, Accuracy: 0.8433
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 5 - Loss: 0.8589, Accuracy: 0.8425
client is : e4de7dd280104ce28d27917150948d31 - Round 5 - Loss: 0.8964, Accuracy: 0.8383
client is : d616a1ee973043ec8362b5f32a21af6c - Round 5 - Loss: 0.8769, Accuracy: 0.8383
client is : ae707f56a982411491b217763cd7dd78 - Round 5 - Loss: 0.9129, Accuracy: 0.8275
client is : d616a1ee973043ec8362b5f32a21af6c - Round 6 - Loss: 0.7350, Accuracy: 0.8558
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 6 - Loss: 0.7106, Accuracy: 0.8583
client is : 8127f511857a43088bb8bde71b16e222 - Round 6 - Loss: 0.7358, Accuracy: 0.8558
client is : ae707f56a982411491b217763cd7dd78 - Round 6 - Loss: 0.7672, Accuracy: 0.8425
client is : 8127f511857a43088bb8bde71b16e222 - Round 7 - Loss: 0.6357, Accuracy: 0.8692
client is : ae707f56a982411491b217763cd7dd78 - Round 7 - Loss: 0.6709, Accuracy: 0.8525
client is : d616a1ee973043ec8362b5f32a21af6c - Round 7 - Loss: 0.6426, Accuracy: 0.8642
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 7 - Loss: 0.6128, Accuracy: 0.8683
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 8 - Loss: 0.5448, Accuracy: 0.8817
client is : d616a1ee973043ec8362b5f32a21af6c - Round 8 - Loss: 0.5791, Accuracy: 0.8717
client is : 8127f511857a43088bb8bde71b16e222 - Round 8 - Loss: 0.5656, Accuracy: 0.8750
client is : ae707f56a982411491b217763cd7dd78 - Round 8 - Loss: 0.6046, Accuracy: 0.8575
client is : 8127f511857a43088bb8bde71b16e222 - Round 9 - Loss: 0.5146, Accuracy: 0.8817
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 9 - Loss: 0.4954, Accuracy: 0.8925
client is : d616a1ee973043ec8362b5f32a21af6c - Round 9 - Loss: 0.5337, Accuracy: 0.8758
client is : ae707f56a982411491b217763cd7dd78 - Round 9 - Loss: 0.5567, Accuracy: 0.8633
client is : ae707f56a982411491b217763cd7dd78 - Round 10 - Loss: 0.5208, Accuracy: 0.8692
client is : d616a1ee973043ec8362b5f32a21af6c - Round 10 - Loss: 0.5002, Accuracy: 0.8800
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 10 - Loss: 0.4583, Accuracy: 0.8958
client is : 8127f511857a43088bb8bde71b16e222 - Round 10 - Loss: 0.4763, Accuracy: 0.8842
client is : ae707f56a982411491b217763cd7dd78 - Round 11 - Loss: 0.4927, Accuracy: 0.8742
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 11 - Loss: 0.4294, Accuracy: 0.8942
client is : d616a1ee973043ec8362b5f32a21af6c - Round 11 - Loss: 0.4743, Accuracy: 0.8842
client is : 8127f511857a43088bb8bde71b16e222 - Round 11 - Loss: 0.4469, Accuracy: 0.8858
client is : d616a1ee973043ec8362b5f32a21af6c - Round 12 - Loss: 0.4546, Accuracy: 0.8842
client is : 8127f511857a43088bb8bde71b16e222 - Round 12 - Loss: 0.4232, Accuracy: 0.8917
client is : ae707f56a982411491b217763cd7dd78 - Round 12 - Loss: 0.4707, Accuracy: 0.8758
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 12 - Loss: 0.4066, Accuracy: 0.9033
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 13 - Loss: 0.3878, Accuracy: 0.9067
client is : 8127f511857a43088bb8bde71b16e222 - Round 13 - Loss: 0.4038, Accuracy: 0.8933
client is : d616a1ee973043ec8362b5f32a21af6c - Round 13 - Loss: 0.4384, Accuracy: 0.8875
client is : ae707f56a982411491b217763cd7dd78 - Round 13 - Loss: 0.4529, Accuracy: 0.8783
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 14 - Loss: 0.3718, Accuracy: 0.9067
client is : ae707f56a982411491b217763cd7dd78 - Round 14 - Loss: 0.4379, Accuracy: 0.8825
client is : 8127f511857a43088bb8bde71b16e222 - Round 14 - Loss: 0.3879, Accuracy: 0.8992
client is : d616a1ee973043ec8362b5f32a21af6c - Round 14 - Loss: 0.4248, Accuracy: 0.8892
client is : 8127f511857a43088bb8bde71b16e222 - Round 15 - Loss: 0.3746, Accuracy: 0.9000
client is : 4e6fb72bc6804b1d80802ae2a2deeeb2 - Round 15 - Loss: 0.3586, Accuracy: 0.9092
client is : ae707f56a982411491b217763cd7dd78 - Round 15 - Loss: 0.4249, Accuracy: 0.8825
client is : d616a1ee973043ec8362b5f32a21af6c - Round 15 - Loss: 0.4136, Accuracy: 0.8925
"""

# Extraction via regex
pattern = r"client is : (\w+) - Round (\d+) - Loss: ([0-9.]+), Accuracy: ([0-9.]+)"
data = re.findall(pattern, log_text)

# Conversion en DataFrame
df = pd.DataFrame(data, columns=["client", "round", "loss", "accuracy"])
df["round"] = df["round"].astype(int)
df["loss"] = df["loss"].astype(float)
df["accuracy"] = df["accuracy"].astype(float)

# Choisir 5 clients distincts
clients = df["client"].unique()[:5]
df_sel = df[df["client"].isin(clients)]

# Tracer Loss
plt.figure(figsize=(10,5))
for c in clients:
    sub = df_sel[df_sel["client"] == c]
    plt.plot(sub["round"], sub["loss"], marker="o", label=f"Client {c[:6]}")
plt.xlabel("Round")
plt.ylabel("Loss")
plt.title("Loss variation per client")
plt.legend()
plt.grid(True)
plt.show()

# Tracer Accuracy
plt.figure(figsize=(10,5))
for c in clients:
    sub = df_sel[df_sel["client"] == c]
    plt.plot(sub["round"], sub["accuracy"], marker="o", label=f"Client {c[:6]}")
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.title("Accuracy variation per client")
plt.legend()
plt.grid(True)
plt.show()
