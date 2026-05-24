import torch
import os
import sys

# Add parent directory to path to import models
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.graph_encoder import GraphEncoder, load_interactions, build_edge_index
from models.diffusion import DiffusionModel


def main():

    # Setup GPU/CPU device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n===== USING DEVICE: {device} =====")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")

    dataset = "baby"
    data_path = os.path.join(project_root, "processed", dataset)
    features_path = os.path.join(project_root, "features", dataset)

    print("===== STEP 4: DIFFUSION MODEL =====\n")

    # ------------------------
    # Load interactions
    # ------------------------
    user_ids, item_ids = load_interactions(os.path.join(data_path, "train.csv"))

    num_users = max(user_ids) + 1
    num_items = max(item_ids) + 1

    edge_index = build_edge_index(user_ids, item_ids, num_users)
    edge_index = edge_index.to(device)

    # ------------------------
    # Load features
    # ------------------------
    import numpy as np
    text_features = np.load(os.path.join(features_path, "text_features.npy"))
    image_features = np.load(os.path.join(features_path, "image_features.npy"))

    text_features = torch.tensor(text_features, dtype=torch.float).to(device)
    image_features = torch.tensor(image_features, dtype=torch.float).to(device)

    # ------------------------
    # Graph Encoder
    # ------------------------
    print("Initializing Graph Encoder...")
    encoder = GraphEncoder(num_users, num_items).to(device)

    print("Running Graph Encoder...")
    user_emb, item_emb, _, _ = encoder(
        edge_index,
        visual_features=image_features,
        text_features=text_features
    )

    print(f"Graph Encoder Output: {item_emb.shape}")

    # ------------------------
    # Diffusion Model
    # ------------------------
    print("Initializing Diffusion Model...")
    diffusion = DiffusionModel().to(device)

    # Generate views
    view1, view2 = diffusion.generate_views(item_emb)

    print("View1 shape:", view1.shape)
    print("View2 shape:", view2.shape)

    # Compute loss
    loss = diffusion.diffusion_loss(item_emb)

    print("Diffusion Loss:", loss.item())

    print("\nStep 4 completed successfully!")


if __name__ == "__main__":
    main()