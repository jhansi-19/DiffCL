import sys
import os

# Allow importing from project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import numpy as np
import json

from models.graph_encoder import GraphEncoder, load_interactions, build_edge_index


def main():

    # Setup GPU/CPU device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"USING DEVICE: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"{'='*60}\n")

    datasets = ["baby", "sports", "video"]

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Processing Graph Encoder with dataset: {dataset}")
        print(f"{'='*60}\n")

        # -------------------------
        # Paths
        # -------------------------
        train_path = os.path.join(project_root, "processed", dataset, "train.csv")
        item_map_path = os.path.join(project_root, "processed", dataset, "items.json")

        text_feat_path = os.path.join(project_root, "features", dataset, "text_features.npy")
        image_feat_path = os.path.join(project_root, "features", dataset, "image_features.npy")

        # Check if files exist
        if not os.path.exists(train_path):
            print(f"Training data not found for {dataset}, skipping...")
            continue

        # -------------------------
        # Load interaction data
        # -------------------------
        user_ids, item_ids = load_interactions(train_path)

        num_users = int(max(user_ids)) + 1

        with open(item_map_path, "r") as f:
            item_map = json.load(f)

        num_items = len(item_map)

        print(f"Users: {num_users}")
        print(f"Items: {num_items}")

        # -------------------------
        # Build graph
        # -------------------------
        edge_index = build_edge_index(user_ids, item_ids, num_users)
        edge_index = edge_index.to(device)

        print(f"Edge index shape: {edge_index.shape}")

        # -------------------------
        # Load multimodal features
        # -------------------------
        text_features = torch.tensor(np.load(text_feat_path), dtype=torch.float32).to(device)
        image_features = torch.tensor(np.load(image_feat_path), dtype=torch.float32).to(device)

        print(f"Text features shape: {text_features.shape}")
        print(f"Image features shape: {image_features.shape}")

        # -------------------------
        # Initialize encoder
        # -------------------------
        print("Initializing Graph Encoder...")
        encoder = GraphEncoder(num_users, num_items).to(device)

        # -------------------------
        # Forward pass
        # -------------------------
        print("Running forward pass...")
        user_emb, item_emb, vis_emb, text_emb = encoder(
            edge_index,
            visual_features=image_features,
            text_features=text_features
        )

        # -------------------------
        # Print outputs
        # -------------------------
        print("\nOutput Embeddings")
        print("-" * 40)

        print(f"User embeddings: {user_emb.shape}")
        print(f"Item embeddings: {item_emb.shape}")

        if vis_emb is not None:
            print(f"Visual embeddings: {vis_emb.shape}")

        if text_emb is not None:
            print(f"Text embeddings: {text_emb.shape}")

        # -------------------------
        # Save embeddings for downstream tasks
        # -------------------------
        os.makedirs(os.path.join(project_root, "processed"), exist_ok=True)
        torch.save(item_emb, os.path.join(project_root, "processed", f"{dataset}_item_emb.pt"))
        print(f"\n✓ Item embeddings saved to processed/{dataset}_item_emb.pt")

    print(f"\n{'='*60}")
    print("✓ Graph Encoder processing completed for all datasets!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()