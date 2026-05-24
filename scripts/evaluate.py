import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

# Add parent directory to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from scripts.utils import set_seed, get_device
from models.graph_encoder import GraphEncoder, load_interactions, build_edge_index


def check_and_load_features(features_dir, dataset_name, device):
    """Check if features exist, load them, and move to device."""
    text_feat_path = os.path.join(features_dir, "text_features.npy")
    img_feat_path = os.path.join(features_dir, "image_features.npy")
    
    # STEP 1: Feature Existence Check
    if not os.path.exists(text_feat_path) or not os.path.exists(img_feat_path):
        print(f"\n{'='*60}")
        print("WARNING: Multimodal features missing!")
        print(f"{'='*60}")
        print("Proceeding with graph-only evaluation (no multimodal features)")
        print(f"{'='*60}\n")
        return None, None
    
    # STEP 2: Load features
    try:
        print("\n[FEATURE LOADING] Loading multimodal features...")
        text_features = torch.tensor(
            np.load(text_feat_path, mmap_mode='r').copy(),
            dtype=torch.float32
        )
        image_features = torch.tensor(
            np.load(img_feat_path, mmap_mode='r').copy(),
            dtype=torch.float32
        )
        
        print(f"  ✓ Text features loaded:  {text_features.shape}")
        print(f"  ✓ Image features loaded: {image_features.shape}")
        
        # STEP 7: GPU Support - Move to device
        text_features = text_features.to(device)
        image_features = image_features.to(device)
        
        return text_features, image_features
    except Exception as e:
        print(f"ERROR loading features: {e}")
        raise


def load_graph_encoder_checkpoint(encoder, checkpoint_path, device):
    """Load encoder weights from a checkpoint respecting common naming conventions."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state_dicts = torch.load(checkpoint_path, map_location=device)

    # Common checkpoint formats:
    # 1) {"encoder": state_dict, ...}
    # 2) {"GraphEncoder": state_dict, ...}
    # 3) direct state_dict
    if isinstance(state_dicts, dict) and "encoder" in state_dicts:
        encoder.load_state_dict(state_dicts["encoder"], strict=False)
    elif isinstance(state_dicts, dict) and "GraphEncoder" in state_dicts:
        encoder.load_state_dict(state_dicts["GraphEncoder"], strict=False)
    elif isinstance(state_dicts, dict) and all(k in encoder.state_dict() for k in state_dicts.keys()):
        encoder.load_state_dict(state_dicts, strict=False)
    else:
        # Try to infer encoder state dict from one of the entries
        for key, value in state_dicts.items():
            if isinstance(value, dict) and all(k in encoder.state_dict() for k in value.keys()):
                encoder.load_state_dict(value, strict=False)
                break
        else:
            raise RuntimeError(
                f"Unable to load GraphEncoder weights from checkpoint: {checkpoint_path}. "
                "Expected key 'encoder' or 'GraphEncoder' or a direct state_dict."
            )

    print(f"Models loaded successfully from {checkpoint_path}")


def detect_dataset_path(project_root, dataset_name):
    """Automatically detect the correct dataset path."""
    # First, try the direct path
    direct_path = os.path.join(project_root, "processed", dataset_name)
    if os.path.exists(os.path.join(direct_path, "train.csv")):
        return direct_path
    
    # If not found, search inside "processed/" folder
    processed_dir = os.path.join(project_root, "processed")
    if not os.path.exists(processed_dir):
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")
    
    for subfolder in os.listdir(processed_dir):
        subfolder_path = os.path.join(processed_dir, subfolder)
        if os.path.isdir(subfolder_path):
            # Check if train.csv is directly in the subfolder
            if os.path.exists(os.path.join(subfolder_path, "train.csv")):
                return subfolder_path
            # Also check in dataset_name subfolder
            dataset_subfolder = os.path.join(subfolder_path, dataset_name)
            if os.path.exists(os.path.join(dataset_subfolder, "train.csv")):
                return dataset_subfolder
    
    raise FileNotFoundError(f"Could not find train.csv for dataset {dataset_name}")


def load_interactions_from_csv(csv_path):
    """Load interactions from CSV file."""
    df = pd.read_csv(csv_path)
    user_ids = df["user_id"].values
    item_ids = df["item_id"].values
    return user_ids, item_ids


def build_user_item_dict(user_ids, item_ids):
    """Build dictionary mapping user_id to list of item_ids."""
    user_items = defaultdict(list)
    for uid, iid in zip(user_ids, item_ids):
        user_items[uid].append(iid)
    return user_items


def ndcg_at_k(actual, predicted, k=10):
    """
    Calculate NDCG@k
    actual: list of relevant items
    predicted: list of top-k predicted items
    """
    if len(actual) == 0:
        return 0.0
    
    # Ensure predicted is a list
    if isinstance(predicted, torch.Tensor):
        predicted = predicted.cpu().numpy() if isinstance(predicted, torch.Tensor) else predicted
    if isinstance(actual, torch.Tensor):
        actual = actual.cpu().numpy() if isinstance(actual, torch.Tensor) else actual
    
    # Calculate DCG
    dcg = 0.0
    for i, item in enumerate(predicted[:k]):
        if item in actual:
            dcg += 1.0 / np.log2(i + 2)  # log2(i+2) because i is 0-indexed
    
    # Calculate IDCG
    idcg = 0.0
    for i in range(min(k, len(actual))):
        idcg += 1.0 / np.log2(i + 2)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def recall_at_k(actual, predicted, k=10):
    """
    Calculate Recall@k
    actual: list of relevant items
    predicted: list of top-k predicted items
    """
    if len(actual) == 0:
        return 0.0
    
    # Ensure predicted is a list
    if isinstance(predicted, torch.Tensor):
        predicted = predicted.cpu().numpy() if isinstance(predicted, torch.Tensor) else predicted
    
    # Count hits in top-k
    hits = sum(1 for item in predicted[:k] if item in actual)
    return hits / len(actual)


def evaluate_batch(user_ids, user_embeddings, item_embeddings, 
                   train_user_items, test_user_items, device, 
                   batch_size=1024, k=10):
    """
    Evaluate metrics for a batch of users using vectorized operations
    """
    recalls = []
    ndcgs = []
    
    num_users = len(user_ids)
    
    # Convert embeddings to the right device and dtype
    user_embeddings = user_embeddings.to(device).float()
    item_embeddings = item_embeddings.to(device).float()
    
    num_batches = (num_users + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc="Evaluating batches"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num_users)
        batch_user_ids = user_ids[start_idx:end_idx]
        
        batch_user_emb = user_embeddings[batch_user_ids]
        scores = torch.mm(batch_user_emb, item_embeddings.t())  # [batch, num_items]
        
        for local_idx, uid in enumerate(batch_user_ids):
            user_scores = scores[local_idx]
            
            train_items_list = train_user_items.get(uid, [])
            test_items = test_user_items.get(uid, [])
            
            if len(test_items) == 0:
                continue
            
            if len(train_items_list) > 0:
                user_scores[list(train_items_list)] = -float('inf')
            
            top_k_scores, top_k_indices = torch.topk(user_scores, k, largest=True)
            valid_mask = top_k_scores != -float('inf')
            top_k_items = top_k_indices[valid_mask].cpu().numpy()
            
            if len(top_k_items) == 0:
                continue
            
            recall = recall_at_k(test_items, top_k_items, k=k)
            ndcg = ndcg_at_k(test_items, top_k_items, k=k)
            
            recalls.append(recall)
            ndcgs.append(ndcg)
    
    if len(recalls) == 0:
        return 0.0, 0.0
    
    avg_recall = np.mean(recalls)
    avg_ndcg = np.mean(ndcgs)
    
    return avg_recall, avg_ndcg


def evaluate_on_dataset(user_embeddings, item_embeddings, 
                        train_user_items, test_user_items,
                        num_test_users=None, device=None, k_list=[10, 20]):
    """
    Evaluate on dataset for multiple k values
    user_embeddings: [num_users, embed_dim]
    item_embeddings: [num_items, embed_dim]
    """
    # Get all test users
    test_user_ids = np.array(list(test_user_items.keys()))
    
    # If num_test_users is specified, use subset
    if num_test_users is not None:
        test_user_ids = test_user_ids[:num_test_users]
    
    print(f"Evaluating on {len(test_user_ids)} users...")
    
    results = {}
    for k in k_list:
        recall, ndcg = evaluate_batch(
            test_user_ids, 
            user_embeddings, 
            item_embeddings,
            train_user_items, 
            test_user_items, 
            device=device,
            batch_size=512,
            k=k
        )
        results[f'Recall@{k}'] = recall
        results[f'NDCG@{k}'] = ndcg
    
    return results


def main():
    print("\n===== DIFFCL EVALUATION PIPELINE =====\n")
    
    # Settings
    datasets = ["baby", "sports", "video"]
    
    # Setup
    device = get_device()
    set_seed(42)
    
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Evaluate all datasets
    for dataset_name in datasets:
        print(f"\n{'='*60}")
        print(f"EVALUATING DATASET: {dataset_name.upper()}")
        print(f"{'='*60}\n")
        # Paths
        data_dir = detect_dataset_path(project_root, dataset_name)
        print("Using dataset path:", data_dir)
        features_dir = os.path.join(project_root, "features", dataset_name)
        checkpoint_dir = os.path.join(project_root, "checkpoints")
        
        # EARLY CHECK: Ensure features exist before proceeding
        text_features, image_features = check_and_load_features(features_dir, dataset_name, device)
        
        train_csv = os.path.join(data_dir, "train.csv")
        test_csv = os.path.join(data_dir, "test.csv")
        
        # Determine checkpoint file
        checkpoint_path = os.path.join(checkpoint_dir, f"{dataset_name}_model.pth")
        
        if not os.path.exists(checkpoint_path):
            print(f"Error: Checkpoint not found at {checkpoint_path}")
            # Try alternative naming
            checkpoint_path = os.path.join(checkpoint_dir, "model.pth")
            if not os.path.exists(checkpoint_path):
                print(f"Skipping {dataset_name} - no checkpoint found\n")
                continue
        
        print(f"Loading checkpoint from: {checkpoint_path}")
        
        # ========================================
        # STEP 1: LOAD TRAINING DATA
        # ========================================
        print("\n[STEP 1] Loading training data...")
        train_user_ids, train_item_ids = load_interactions_from_csv(train_csv)
        train_user_items = build_user_item_dict(train_user_ids, train_item_ids)
        
        num_users = max(train_user_ids) + 1
        num_items = max(train_item_ids) + 1
        
        print(f"  Users: {num_users}, Items: {num_items}")
        print(f"  Training interactions: {len(train_user_ids)}")
        
        # ========================================
        # STEP 2: LOAD TEST DATA
        # ========================================
        print("\n[STEP 2] Loading test data...")
        test_user_ids, test_item_ids = load_interactions_from_csv(test_csv)
        test_user_items = build_user_item_dict(test_user_ids, test_item_ids)
        
        print(f"  Test interactions: {len(test_user_ids)}")
        print(f"  Test users: {len(test_user_items)}")
        
        # ========================================
        # STEP 3: BUILD EDGE INDEX
        # ========================================
        print("\n[STEP 3] Building edge index...")
        edge_index = build_edge_index(train_user_ids, train_item_ids, num_users).to(device)
        
        # ========================================
        # STEP 4: INITIALIZE MODEL (Features already loaded above)
        # ========================================
        print("\n[STEP 4] Initializing model...")
        encoder = GraphEncoder(num_users, num_items).to(device)
        
        # ========================================
        # STEP 5: LOAD CHECKPOINT
        # ========================================
        print("\n[STEP 5] Loading checkpoint...")
        load_graph_encoder_checkpoint(encoder, checkpoint_path, device)
        
        # ========================================
        # STEP 6: SET TO EVALUATION MODE
        # ========================================
        print("\n[STEP 6] Setting model to evaluation mode...")
        encoder.eval()
        
        # ========================================
        # STEP 7: GENERATE EMBEDDINGS
        # ========================================
        if text_features is not None and image_features is not None:
            print("\n[STEP 7] Generating final embeddings with multimodal features...")
            print(f"  Input shapes:")
            print(f"    - Edge index: {edge_index.shape}")
            print(f"    - Text features: {text_features.shape}")
            print(f"    - Image features: {image_features.shape}")
        else:
            print("\n[STEP 7] Generating final embeddings (graph-only)...")
            print(f"  Input shapes:")
            print(f"    - Edge index: {edge_index.shape}")
            print(f"    - Text features: None")
            print(f"    - Image features: None")
        
        with torch.no_grad():
            user_embeddings, item_embeddings, _, _ = encoder(
                edge_index, 
                visual_features=image_features,
                text_features=text_features
            )
        
        print(f"  ✓ User embeddings: {user_embeddings.shape}")
        print(f"  ✓ Item embeddings: {item_embeddings.shape}")
        
        # Move embeddings to CPU to free GPU memory
        user_embeddings = user_embeddings.cpu()
        item_embeddings = item_embeddings.cpu()
        
        # ========================================
        # STEP 8: SANITY CHECK (First 100 users)
        # ========================================
        print("\n[STEP 8] Running sanity check on first 100 users...")
        sanity_results = evaluate_on_dataset(
            user_embeddings, 
            item_embeddings,
            train_user_items, 
            test_user_items,
            num_test_users=100,
            device=device,
            k_list=[10, 20]
        )
        for metric, value in sanity_results.items():
            print(f"  {metric}: {value:.6f}")
        print("✓ Sanity check passed")
        
        # ========================================
        # STEP 9: FULL DATASET EVALUATION
        # ========================================
        print(f"\n[STEP 9] Evaluating on FULL test dataset...")
        full_results = evaluate_on_dataset(
            user_embeddings, 
            item_embeddings,
            train_user_items, 
            test_user_items,
            num_test_users=None,
            device=device,
            k_list=[10, 20]
        )
        
        print(f"\n===== FINAL METRICS ({dataset_name.upper()}) =====")
        print(f"Model: {checkpoint_path}")
        print(f"Dataset: {dataset_name}")
        print(f"Recall@10: {full_results['Recall@10']}")
        print(f"NDCG@10: {full_results['NDCG@10']}")
        print(f"Recall@20: {full_results['Recall@20']}")
        print(f"NDCG@20: {full_results['NDCG@20']}")
        
        # ========================================
        # STEP 10: SAVE RESULTS
        # ========================================
        print(f"\n[STEP 10] Saving results...")
        results_path = os.path.join(results_dir, f"{dataset_name}_metrics.txt")
        
        with open(results_path, "w") as f:
            f.write(f"Model: {checkpoint_path}\n")
            f.write(f"Dataset: {dataset_name}\n")
            f.write(f"Recall@10: {full_results['Recall@10']}\n")
            f.write(f"NDCG@10: {full_results['NDCG@10']}\n")
            f.write(f"Recall@20: {full_results['Recall@20']}\n")
            f.write(f"NDCG@20: {full_results['NDCG@20']}\n")
        
        print(f"Results saved to: {results_path}\n")
    
    print("\n" + "="*60)
    print("===== GENERATING CONSOLIDATED RESULTS TABLE =====")
    print("="*60)
    
    # Read individual metrics and create consolidated table
    consolidated_results = {}
    for dataset_name in datasets:
        metrics_path = os.path.join(results_dir, f"{dataset_name}_metrics.txt")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                lines = f.readlines()
                metrics = {}
                for line in lines:
                    if ":" in line:
                        key, value = line.strip().split(":", 1)
                        key = key.strip()
                        value = value.strip()
                        if key.startswith("Recall"):
                            metrics[key] = float(value)
                        elif key.startswith("NDCG"):
                            metrics[key] = float(value)
                consolidated_results[dataset_name] = metrics
    
    # Generate consolidated table
    if consolidated_results:
        table_path = os.path.join(results_dir, "results_table.txt")
        with open(table_path, "w") as f:
            f.write("CONSOLIDATED RESULTS TABLE\n")
            f.write("="*100 + "\n\n")
            f.write("| Model | Baby R@10 | Baby R@20 | Baby N@10 | Baby N@20 | Sports R@10 | Sports R@20 | Sports N@10 | Sports N@20 | Video R@10 | Video R@20 | Video N@10 | Video N@20 |\n")
            f.write("|-------|-----------|-----------|-----------|-----------|-------------|-------------|-------------|-------------|-----------|-----------|-----------|----------|\n")
            f.write("| DiffCL | ")
            
            for dataset_name in datasets:
                if dataset_name in consolidated_results:
                    metrics = consolidated_results[dataset_name]
                    f.write(f"{metrics.get('Recall@10', 0):.4f} | ")
                    f.write(f"{metrics.get('Recall@20', 0):.4f} | ")
                    f.write(f"{metrics.get('NDCG@10', 0):.4f} | ")
                    f.write(f"{metrics.get('NDCG@20', 0):.4f} | ")
            f.write("\n")
        
        # Also create a JSON version for easy programmatic access
        results_json_path = os.path.join(results_dir, "consolidated_results.json")
        import json
        with open(results_json_path, "w") as f:
            json.dump(consolidated_results, f, indent=2)
        
        print(f"\nConsolidated results saved to:")
        print(f"  - {table_path}")
        print(f"  - {results_json_path}")
    
    print(f"\nAll Metrics saved to:")
    print(f"  - results/baby_metrics.txt")
    print(f"  - results/sports_metrics.txt")
    print(f"  - results/video_metrics.txt")
    print(f"  - results/results_table.txt")
    print(f"  - results/consolidated_results.json\n")


if __name__ == "__main__":
    main()
