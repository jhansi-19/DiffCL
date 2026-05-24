import torch
import torch.nn as nn
import numpy as np
import pandas as pd


def load_interactions(dataset_path):
    """
    Load interaction data from train.csv

    Returns
    -------
    user_ids : np.ndarray
    item_ids : np.ndarray
    """
    df = pd.read_csv(dataset_path)
    user_ids = df["user_id"].values
    item_ids = df["item_id"].values
    return user_ids, item_ids


def build_edge_index(user_ids, item_ids, num_users):
    """
    Build bipartite graph edge index
    """

    user_tensor = torch.tensor(user_ids, dtype=torch.long)
    item_tensor = torch.tensor(item_ids, dtype=torch.long) + num_users

    # create undirected edges
    row = torch.cat([user_tensor, item_tensor])
    col = torch.cat([item_tensor, user_tensor])

    edge_index = torch.stack([row, col], dim=0)

    return edge_index


class GCNLayer(nn.Module):
    """
    Simple GCN propagation layer
    """

    def __init__(self):
        super(GCNLayer, self).__init__()

    def forward(self, x, edge_index):

        row, col = edge_index

        # compute node degrees
        deg = torch.bincount(row, minlength=x.size(0)).float()
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0

        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        adj = torch.sparse_coo_tensor(
            edge_index, norm, (x.size(0), x.size(0))
        )

        out = torch.sparse.mm(adj, x)

        return out


class GraphEncoder(nn.Module):

    def __init__(
        self,
        num_users,
        num_items,
        embed_dim=64,
        vis_dim=2048,
        text_dim=768,
        num_layers=2,
    ):
        super(GraphEncoder, self).__init__()

        self.num_users = num_users
        self.num_items = num_items

        # -------------------------
        # Embedding layers
        # -------------------------

        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_id_embedding = nn.Embedding(num_items, embed_dim)

        # -------------------------
        # Multimodal projections
        # -------------------------

        self.vis_proj = nn.Linear(vis_dim, embed_dim)
        self.text_proj = nn.Linear(text_dim, embed_dim)

        # -------------------------
        # GCN layers
        # -------------------------

        self.gcn_layers = nn.ModuleList(
            [GCNLayer() for _ in range(num_layers)]
        )

    def forward(
        self,
        edge_index,
        visual_features=None,
        text_features=None,
    ):

        device = edge_index.device

        # -------------------------
        # base embeddings
        # -------------------------

        user_emb = self.user_embedding.weight
        item_emb = self.item_id_embedding.weight

        proj_vis_emb = None
        proj_text_emb = None

        # -------------------------
        # visual modality
        # -------------------------

        if visual_features is not None:
            visual_features = visual_features.to(device)
            proj_vis_emb = self.vis_proj(visual_features)
            item_emb = item_emb + proj_vis_emb

        # -------------------------
        # text modality
        # -------------------------

        if text_features is not None:
            text_features = text_features.to(device)
            proj_text_emb = self.text_proj(text_features)
            item_emb = item_emb + proj_text_emb

        # -------------------------
        # combine user + item nodes
        # -------------------------

        x = torch.cat([user_emb, item_emb], dim=0)

        embeddings = [x]

        # -------------------------
        # graph propagation
        # -------------------------

        for gcn in self.gcn_layers:
            x = gcn(x, edge_index)
            embeddings.append(x)

        # -------------------------
        # layer aggregation
        # -------------------------

        x = torch.stack(embeddings, dim=0).mean(dim=0)

        updated_user_emb = x[: self.num_users]
        updated_item_emb = x[self.num_users :]

        return (
            updated_user_emb,
            updated_item_emb,
            proj_vis_emb,
            proj_text_emb,
        )