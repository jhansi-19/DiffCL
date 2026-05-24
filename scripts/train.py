import os
import sys
import torch
import torch.optim as optim
import numpy as np

# Add parent directory to path to import models and scripts
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from scripts.dataloader import get_dataloader
from scripts.utils import set_seed, get_device, save_model

from models.graph_encoder import GraphEncoder, load_interactions, build_edge_index
from models.diffusion import DiffusionModel
from models.projection import ProjectionHead
from models.contrastive import DiffCLLoss
from models.semantic_alignment import SemanticAlignment
from models.bpr_loss import BPRLoss

"""
=========================================================
GOOGLE COLAB INSTRUCTIONS

To run this training script on Google Colab with GPU:

Step 1: 
Upload your `DiffCL_Project` zip file to Google Drive and extract it.

Step 2: 
Mount your Google Drive in Colab by running this cell:
```python
from google.colab import drive
drive.mount('/content/drive')
```

Step 3: 
Navigate to the project directory:
```python
%cd /content/drive/MyDrive/DiffCL_Project
```

Step 4: 
Install necessary dependencies:
```python
!pip install torch torchvision numpy pandas tqdm
```

Step 5: 
Run the training script:
```python
!python scripts/train.py
```
=========================================================
"""

def train():
    # SETTINGS
    dataset_name = "baby" # change to sports or video as needed
    batch_size = 1024
    learning_rate = 0.001
    epochs = 20 # for demonstration

    print("\n===== DIFFCL TRAINING PIPELINE =====")
    
    # STEP 3: DEVICE
    device = get_device()
    set_seed(42)

    data_dir = os.path.join(project_root, "processed", dataset_name)
    features_dir = os.path.join(project_root, "features", dataset_name)
    train_csv = os.path.join(data_dir, "train.csv")
    
    # Load user-item interactions to get total counts
    user_ids, item_ids = load_interactions(train_csv)
    num_users = max(user_ids) + 1
    num_items = max(item_ids) + 1
    
    print(f"Dataset: {dataset_name} | Users: {num_users} | Items: {num_items}")

    # STEP 1: LOAD DATA
    print("Initializing DataLoader...")
    dataloader = get_dataloader(train_csv, num_items, batch_size=batch_size, shuffle=True)
    
    # Full graph edge index
    edge_index = build_edge_index(user_ids, item_ids, num_users).to(device)
    
    # Load visual & textual features (if they exist for the dataset)
    print("Loading Multimodal Features...")
    try:
        text_features = torch.tensor(np.load(os.path.join(features_dir, "text_features.npy")), dtype=torch.float).to(device)
        image_features = torch.tensor(np.load(os.path.join(features_dir, "image_features.npy")), dtype=torch.float).to(device)
        use_multimodal = True
        print("✓ Multimodal features loaded successfully")
    except Exception as e:
        print("Warning: Multimodal features not found, they will not be used.")
        text_features, image_features = None, None
        use_multimodal = False

    # STEP 2: LOAD MODELS
    print("Initializing Models...")
    encoder = GraphEncoder(num_users, num_items).to(device)
    diffusion = DiffusionModel().to(device)
    projector = ProjectionHead().to(device)
    contrastive = DiffCLLoss().to(device)
    semantic_align = SemanticAlignment().to(device)
    bpr_loss = BPRLoss().to(device)

    # Dictionary for saving models
    models = {
        'encoder': encoder,
        'diffusion': diffusion,
        'projector': projector,
        'contrastive': contrastive, # has no weights, but good for completeness
        'semantic_align': semantic_align, 
        'bpr_loss': bpr_loss
    }

    # STEP 5: OPTIMIZER
    # Collect all parameters that require gradients
    all_params = list(encoder.parameters()) + list(diffusion.parameters()) + list(projector.parameters())
    optimizer = optim.Adam(all_params, lr=learning_rate)

    # STEP 8: FAST TEST (SANITY CHECK)
    print("\n--- FAST TEST (SANITY CHECK) ---")
    encoder.train()
    batch = next(iter(dataloader))
    user_batch, pos_batch, neg_batch = [b.to(device) for b in batch]
    
    # Forward pass
    user_emb, item_emb, vis_emb, text_emb = encoder(edge_index, visual_features=image_features, text_features=text_features)
    u = user_emb[user_batch]
    pos = item_emb[pos_batch]
    neg = item_emb[neg_batch]
    
    l_bpr = bpr_loss(u, pos, neg)
    
    # Only compute alignment loss if multimodal features are available
    if use_multimodal:
        l_align = semantic_align(item_emb, vis_emb, text_emb)
    else:
        l_align = torch.tensor(0.0, device=device)
    
    # Diffusion contrastive on current mini-batch items (prevents 30GB OOM)
    batch_items = torch.unique(torch.cat([pos_batch, neg_batch]))
    i_emb = item_emb[batch_items]
    
    v1, v2 = diffusion.generate_views(i_emb)
    z1 = projector(v1)
    z2 = projector(v2)
    l_diff = contrastive(z1, z2, i_emb)
    
    total = l_bpr + l_align + l_diff
    optimizer.zero_grad()
    total.backward()
    optimizer.step()
    print("Sanity check passed\n")

    # STEP 4: TRAINING LOOP
    print("===== STARTING TRAINING =====")
    for epoch in range(1, epochs + 1):
        encoder.train()
        total_epoch_loss = 0.0
        
        for batch_idx, (user_batch, pos_batch, neg_batch) in enumerate(dataloader):
            user_batch = user_batch.to(device)
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            # Encoder full pass (with multimodal features)
            user_emb, item_emb, vis_emb, text_emb = encoder(edge_index, visual_features=image_features, text_features=text_features)
            
            # Extract batch embeddings
            u = user_emb[user_batch]
            pos = item_emb[pos_batch]
            neg = item_emb[neg_batch]
            
            # Sub-losses
            loss_bpr = bpr_loss(u, pos, neg)
            
            # Only compute alignment loss if multimodal features are available
            if use_multimodal:
                loss_align = semantic_align(item_emb, vis_emb, text_emb)
            else:
                loss_align = torch.tensor(0.0, device=device)
            
            # Diffusion instance contrastive on current mini-batch items
            batch_items = torch.unique(torch.cat([pos_batch, neg_batch]))
            i_emb = item_emb[batch_items]
            
            v1, v2 = diffusion.generate_views(i_emb)
            z1 = projector(v1)
            z2 = projector(v2)
            loss_diff = contrastive(z1, z2, i_emb)
            
            # Total Loss
            loss = loss_bpr + loss_align + loss_diff
            
            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_epoch_loss += loss.item()
            
        avg_loss = total_epoch_loss / len(dataloader)
        
        # STEP 6: LOGGING
        print(f"Epoch {epoch} | Loss: {avg_loss:.4f}")

    # STEP 7: SAVE MODEL
    print("\nTraining completed.")
    checkpoint_dir = os.path.join(project_root, "checkpoints")
    save_model(models, os.path.join(checkpoint_dir, f"{dataset_name}_model.pth"))

if __name__ == "__main__":
    train()
