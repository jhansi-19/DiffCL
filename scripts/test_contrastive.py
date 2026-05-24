import torch
import os
import sys
import numpy as np

# Add parent directory to path to import models
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.graph_encoder import GraphEncoder, load_interactions, build_edge_index
from models.diffusion import DiffusionModel
from models.projection import ProjectionHead
from models.contrastive import DiffCLLoss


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

    print("===== STEP 5: DIFFCL CONTRASTIVE (FULL DATASET) =====\n")

    # Load data
    user_ids, item_ids = load_interactions(os.path.join(data_path, "train.csv"))

    # Process FULL dataset (no subsetting)
    num_users = max(user_ids) + 1
    num_items = max(item_ids) + 1

    print(f"Number of users: {num_users}")
    print(f"Number of items: {num_items}")
    print(f"Total interactions: {len(user_ids)}\n")

    edge_index = build_edge_index(user_ids, item_ids, num_users)
    edge_index = edge_index.to(device)

    text = torch.tensor(np.load(os.path.join(features_path, "text_features.npy")), dtype=torch.float)
    image = torch.tensor(np.load(os.path.join(features_path, "image_features.npy")), dtype=torch.float)
    
    # Move features to device
    text = text.to(device)
    image = image.to(device)

    # Models
    print("Initializing models...")
    encoder = GraphEncoder(num_users, num_items).to(device)
    diffusion = DiffusionModel().to(device)
    projector = ProjectionHead().to(device)
    contrastive = DiffCLLoss().to(device)

    print("Running Graph Encoder...")
    _, item_emb, _, _ = encoder(edge_index, visual_features=image, text_features=text)
    print(f"Item embeddings shape: {item_emb.shape}")

    # Step 4
    print("Generating diffusion views...")
    v1, v2 = diffusion.generate_views(item_emb)
    print(f"View shapes: {v1.shape}, {v2.shape}")

    # Step 5
    print("Running projection head...")
    z1 = projector(v1)
    z2 = projector(v2)
    print(f"Projected shapes: {z1.shape}, {z2.shape}")

    # Step 7: Compute contrastive loss with batch-wise processing for memory efficiency
    print("\nComputing contrastive loss (batch-wise for memory efficiency)...")
    
    batch_size = 5000  # Process in batches to avoid OOM
    total_loss = 0.0
    num_batches = (item_emb.shape[0] + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, item_emb.shape[0])
        
        z1_batch = z1[batch_start:batch_end]
        z2_batch = z2[batch_start:batch_end]
        item_emb_batch = item_emb[batch_start:batch_end]
        
        loss_batch = contrastive(z1_batch, z2_batch, item_emb_batch)
        total_loss += loss_batch.item() * (batch_end - batch_start)
        
        print(f"  Batch {batch_idx + 1}/{num_batches}: Loss = {loss_batch.item():.4f}")
    
    avg_loss = total_loss / item_emb.shape[0]
    
    print(f"\nAverage Contrastive Loss: {avg_loss:.4f}")
    print("===== STEP 5 DONE =====")


if __name__ == "__main__":
    main()