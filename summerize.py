import re
import matplotlib.pyplot as plt
from collections import defaultdict

# Example of the log content (replace this with reading from a file)
log_content = """
Round 5 -   Wforgot: [0], Client to unlearn: d616a1ee973043ec8362b5f32a21af6c , Ek_clients: {0: ['4e6fb72bc6804b1d80802ae2a2deeeb2', 'ae707f56a982411491b217763cd7dd78', '8127f511857a43088bb8bde71b16e222']}, fk : {0: 0.10333333333333333} ,
Round 5 -   Wforgot: [0, 1, 2, 3, 4, 5, 6, 7], Client to unlearn: d6ebce59debe4730b99c0939163de3be , Ek_clients: {0: ['7567ad0a0be6412f83f6bbbfc08c7221', '47a72e94a4a8492b95e2343e4d33c73c', '0333a1e058d744e79a828bddf4d6c439'], 1: ['7567ad0a0be6412f83f6bbbfc08c7221', '47a72e94a4a8492b95e2343e4d33c73c', '0333a1e058d744e79a828bddf4d6c439', 'fbb2184333a648538c199fa963252e01'], 2: ['7567ad0a0be6412f83f6bbbfc08c7221', '47a72e94a4a8492b95e2343e4d33c73c', 'fbb2184333a648538c199fa963252e01', '9e527dc1c84f4c77beb1f2580b6a7e35'], 3: ['7567ad0a0be6412f83f6bbbfc08c7221', '47a72e94a4a8492b95e2343e4d33c73c', '8c85c26272b04c5aa497901a2d17fc2e', 'dd9b5ee32b3f417ebe02714541cca32f', 'fa9832ba6eda4ba1b3f1e5f2097adad5'], 4: ['dd9b5ee32b3f417ebe02714541cca32f', '01f470594b7740b9b7a4240dae68f31c', 'fa9832ba6eda4ba1b3f1e5f2097adad5'], 5: ['dd9b5ee32b3f417ebe02714541cca32f', 'fa9832ba6eda4ba1b3f1e5f2097adad5', '01f470594b7740b9b7a4240dae68f31c'], 6: ['dd9b5ee32b3f417ebe02714541cca32f', 'fa9832ba6eda4ba1b3f1e5f2097adad5'], 7: ['dd9b5ee32b3f417ebe02714541cca32f', '8c85c26272b04c5aa497901a2d17fc2e']}, fk : {0: 0.043333333333333335, 1: 0.043333333333333335, 2: 0.043333333333333335, 3: 0.043333333333333335, 4: 0.043333333333333335, 5: 0.043333333333333335, 6: 0.043333333333333335, 7: 0.043333333333333335} ,
"""

# Extract Ek_clients
ek_pattern = re.findall(r"Ek_clients: \{(.*?)\}", log_content)
clients_count = defaultdict(int)

for ek_str in ek_pattern:
    ek_dict = eval("{" + ek_str + "}")
    for k, clients in ek_dict.items():
        clients_count[k] = len(clients)

# Prepare data for the graph
substructures = list(map(int, clients_count.keys()))
num_clients = [clients_count[k] for k in substructures]

# Plot
plt.figure(figsize=(10, 6))
plt.bar(substructures, num_clients, color='steelblue')
plt.xlabel("Unlearning Substructures (Wforgot)")
plt.ylabel("Number of Clients (Ek_clients)")
plt.title("Clients per Unlearning Substructure")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
