import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_networkx
import numpy as np

# ------------------------------
# Encode user input into features
# ------------------------------
def encode_user(age, hobbies):
    """
    Feature vector (size = 8)
    [age_norm, music, sports, games, reading, travel, art, tech]
    """
    hobby_map = {
        "music": 1,
        "sports": 2,
        "games": 3,
        "reading": 4,
        "travel": 5,
        "art": 6,
        "tech": 7
    }

    features = np.zeros(8)
    features[0] = age / 100  # normalize age

    for h in hobbies:
        if h in hobby_map:
            features[hobby_map[h]] = 1

    return features


# ------------------------------
# Build Graph
# ------------------------------
def build_graph():
    G = nx.barabasi_albert_graph(20, 3)

    # initialize dummy users
    for node in G.nodes():
        G.nodes[node]["x"] = np.random.rand(8)

    return G


# ------------------------------
# GCN Model
# ------------------------------
class GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(8, 16)
        self.conv2 = GCNConv(16, 8)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


# ------------------------------
# Recommend Friends
# ------------------------------
def recommend(G, user_features, k=3):
    new_id = max(G.nodes()) + 1
    G.add_node(new_id, x=user_features)

    # connect new user randomly
    for i in list(G.nodes())[:3]:
        G.add_edge(new_id, i)

    data = from_networkx(G)
    data.x = torch.tensor([G.nodes[n]["x"] for n in G.nodes()], dtype=torch.float)

    model = GCN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(100):
        optimizer.zero_grad()
        out = model(data)
        src, dst = data.edge_index
        loss = F.mse_loss(out[src], out[dst])
        loss.backward()
        optimizer.step()

    embeddings = model(data).detach()
    sims = torch.matmul(embeddings[new_id], embeddings.T)
    sims[new_id] = -1e9

    return torch.topk(sims, k).indices.tolist()
