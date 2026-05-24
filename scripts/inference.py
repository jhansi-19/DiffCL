import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

# Add project root to import local modules
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, project_root)

from models.graph_encoder import GraphEncoder, build_edge_index, load_interactions
from scripts.utils import get_device, load_model


def parse_args():
    parser = argparse.ArgumentParser(description="Top-K recommendation inference for DiffCL model")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name under processed/ (e.g. baby, sports, video). If omitted, the first folder under processed/ is used.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint file. If omitted, auto-detect from checkpoints/ folder.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Number of recommendations per user.",
    )
    parser.add_argument(
        "--sample-users",
        type=int,
        default=5,
        help="Number of users to evaluate for sanity check.",
    )
    parser.add_argument(
        "--user-batch-size",
        type=int,
        default=256,
        help="Batch size for scoring users during inference.",
    )
    return parser.parse_args()


def find_checkpoint(dataset_name: Optional[str], checkpoint_arg: Optional[str], device: torch.device) -> str:
    """
    Auto-detect the checkpoint file to load.

    Logic:
    1. If checkpoint_arg is provided and exists, use it
    2. Look in checkpoints/ folder for .pth files
    3. Prefer files with 'model' in the name
    4. If dataset_name is provided, prefer {dataset_name}_model.pth
    5. If multiple exist, pick the largest (full model)
    6. If only one exists, use it
    """
    checkpoints_dir = os.path.join(project_root, "checkpoints")

    # Ensure checkpoints directory exists
    if not os.path.isdir(checkpoints_dir):
        raise FileNotFoundError(f"Checkpoints directory not found: {checkpoints_dir}")

    # If checkpoint_arg is provided and exists, use it
    if checkpoint_arg and os.path.exists(checkpoint_arg):
        file_size = os.path.getsize(checkpoint_arg)
        print(f"[OK] Using provided checkpoint: {checkpoint_arg}")
        print(f"      File size: {file_size / (1024 ** 2):.2f} MB")
        return checkpoint_arg

    # Find all .pth files in checkpoints/
    pth_files = [f for f in os.listdir(checkpoints_dir) if f.endswith(".pth")]

    if not pth_files:
        raise FileNotFoundError(
            f"No .pth file found in checkpoints folder: {checkpoints_dir}"
        )

    # Prioritize files with 'model' in the name
    model_files = [f for f in pth_files if "model" in f.lower()]
    candidates = model_files if model_files else pth_files

    # If dataset_name is provided, prioritize {dataset_name}_model.pth
    if dataset_name:
        dataset_key = dataset_name.split("-")[0]  # Extract base name from timestamped folder
        preferred = f"{dataset_key}_model.pth"
        if preferred in candidates:
            checkpoint_path = os.path.join(checkpoints_dir, preferred)
            file_size = os.path.getsize(checkpoint_path)
            print(f"[OK] Auto-detected checkpoint for '{dataset_key}': {preferred}")
            print(f"      File size: {file_size / (1024 ** 2):.2f} MB")
            return checkpoint_path

    # If multiple candidates, pick the largest file (full model)
    if len(candidates) > 1:
        sizes = []
        for f in candidates:
            path = os.path.join(checkpoints_dir, f)
            sizes.append((f, os.path.getsize(path)))
        sizes.sort(key=lambda x: x[1], reverse=True)
        checkpoint_file = sizes[0][0]
        checkpoint_path = os.path.join(checkpoints_dir, checkpoint_file)
        file_size = sizes[0][1]
        print(f"[OK] Multiple checkpoints found, selected largest: {checkpoint_file}")
        print(f"      File size: {file_size / (1024 ** 2):.2f} MB")
        return checkpoint_path

    # Single candidate
    checkpoint_file = candidates[0]
    checkpoint_path = os.path.join(checkpoints_dir, checkpoint_file)
    file_size = os.path.getsize(checkpoint_path)
    print(f"[OK] Auto-detected checkpoint: {checkpoint_file}")
    print(f"      File size: {file_size / (1024 ** 2):.2f} MB")
    return checkpoint_path


def safe_load_model(encoder: GraphEncoder, checkpoint_path: str, device: torch.device):
    """
    Safely load model checkpoint with fallback options.

    Try:
    1. Load full checkpoint with all model components
    2. If fails, try loading encoder state dict only
    3. If fails, load encoder embedding weights only
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        print(f"\nLoading checkpoint: {checkpoint_path}")
        state_dicts = torch.load(checkpoint_path, map_location=device)

        # If it's a dict of state dicts (from training), extract encoder
        if isinstance(state_dicts, dict):
            if "encoder" in state_dicts:
                print("  Loading encoder from multi-model checkpoint...")
                encoder.load_state_dict(state_dicts["encoder"])
            else:
                print("  Loading full checkpoint (assumed to be encoder)...")
                encoder.load_state_dict(state_dicts)
        else:
            print("  Loading checkpoint as encoder state dict...")
            encoder.load_state_dict(state_dicts)

        print("[OK] Checkpoint loaded successfully")

    except RuntimeError as e:
        print(f"  Warning: Full loading failed ({str(e)[:60]}...)")
        print("  Attempting partial load (embeddings only)...")
        try:
            state_dicts = torch.load(checkpoint_path, map_location=device)
            if isinstance(state_dicts, dict) and "encoder" in state_dicts:
                state_dicts = state_dicts["encoder"]

            # Load only embedding layers
            encoder_state = encoder.state_dict()
            for key in encoder_state.keys():
                if "embedding" in key and key in state_dicts:
                    encoder_state[key] = state_dicts[key]
            encoder.load_state_dict(encoder_state, strict=False)
            print("      [OK] Partial load (embeddings) successful")

        except Exception as e2:
            print(f"      [FAIL] Partial load also failed: {str(e2)[:60]}...")
            raise


def find_dataset(dataset_name: Optional[str]) -> str:
    processed_dir = os.path.join(project_root, "processed")
    if not os.path.isdir(processed_dir):
        raise FileNotFoundError("processed/ directory not found")

    all_dirs = [entry for entry in sorted(os.listdir(processed_dir)) if os.path.isdir(os.path.join(processed_dir, entry))]
    if dataset_name:
        exact_path = os.path.join(processed_dir, dataset_name)
        if os.path.isdir(exact_path):
            return dataset_name

        matches = [entry for entry in all_dirs if entry.startswith(dataset_name)]
        if matches:
            return matches[0]

        raise FileNotFoundError(f"Dataset folder not found: {os.path.join(processed_dir, dataset_name)}")

    if all_dirs:
        return all_dirs[0]

    raise FileNotFoundError("No dataset folder found under processed/")


def load_features(dataset_name: str, device: torch.device):
    features_dir = os.path.join(project_root, "features", dataset_name)
    text_features = None
    image_features = None

    if os.path.isdir(features_dir):
        text_npy = os.path.join(features_dir, "text_features.npy")
        text_pt = os.path.join(features_dir, "text_features.pt")
        if os.path.exists(text_npy):
            text_features = torch.tensor(np.load(text_npy), dtype=torch.float, device=device)
        elif os.path.exists(text_pt):
            text_features = torch.load(text_pt, map_location=device).float()

        image_npy = os.path.join(features_dir, "image_features.npy")
        image_pt = os.path.join(features_dir, "image_features.pt")
        if os.path.exists(image_npy):
            image_features = torch.tensor(np.load(image_npy), dtype=torch.float, device=device)
        elif os.path.exists(image_pt):
            image_features = torch.load(image_pt, map_location=device).float()

        if text_features is not None:
            text_features = text_features.to(device)
        if image_features is not None:
            image_features = image_features.to(device)

    return image_features, text_features


def build_train_interactions(train_csv: str) -> Dict[int, set]:
    df = pd.read_csv(train_csv, usecols=["user_id", "item_id"])
    train_items_by_user: Dict[int, set] = {}
    for user, item in zip(df["user_id"].values, df["item_id"].values):
        train_items_by_user.setdefault(int(user), set()).add(int(item))
    return train_items_by_user


def select_users(train_csv: str, test_csv: Optional[str]) -> List[int]:
    if test_csv and os.path.exists(test_csv):
        df = pd.read_csv(test_csv)
        return sorted(pd.unique(df["user_id"]).tolist())
    df = pd.read_csv(train_csv)
    return sorted(pd.unique(df["user_id"]).tolist())


def compute_embeddings(
    encoder: GraphEncoder,
    edge_index: torch.Tensor,
    visual_features: Optional[torch.Tensor],
    text_features: Optional[torch.Tensor],
):
    with torch.no_grad():
        user_emb, item_emb, _, _ = encoder(
            edge_index,
            visual_features=visual_features,
            text_features=text_features,
        )
    return user_emb, item_emb


def get_recommendations_for_users(
    user_ids: List[int],
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    train_items_by_user: Dict[int, set],
    topk: int,
    user_batch_size: int,
    device: torch.device,
):
    recommendations: Dict[str, List[int]] = {}
    num_items = item_emb.shape[0]
    item_emb_t = item_emb.t()

    for start in range(0, len(user_ids), user_batch_size):
        batch_users = user_ids[start : start + user_batch_size]
        batch_indices = torch.tensor(batch_users, dtype=torch.long, device=device)
        batch_user_emb = user_emb[batch_indices]

        # compute scores for the batch against all items
        scores = torch.matmul(batch_user_emb, item_emb_t)

        # mask out training items by setting their score to -inf
        for row_idx, user_id in enumerate(batch_users):
            seen = train_items_by_user.get(user_id, set())
            if len(seen) == 0:
                continue
            if len(seen) >= num_items:
                scores[row_idx] = -float("inf")
            else:
                seen_idx = torch.tensor(list(seen), dtype=torch.long, device=device)
                scores[row_idx, seen_idx] = -float("inf")

        k = min(topk, num_items)
        topk_scores, topk_indices = torch.topk(scores, k=k, dim=1)

        for row_idx, user_id in enumerate(batch_users):
            user_key = f"user_{user_id}"
            item_logits = topk_indices[row_idx].tolist()
            # if user has seen all items, return an empty list
            if all(score == float("-inf") for score in topk_scores[row_idx].tolist()):
                recommendations[user_key] = []
                continue
            recommendations[user_key] = [int(item_id) for item_id in item_logits if item_id not in train_items_by_user.get(user_id, set())][:topk]

    return recommendations


def print_sample_recommendations(recommendations: Dict[str, List[int]], sample_size: int = 5):
    shown = 0
    for user_key, item_list in list(recommendations.items()):
        print(f"  {user_key} -> {item_list}")
        shown += 1
        if shown >= sample_size:
            break


def main():
    args = parse_args()
    device = get_device()
    dataset_name = find_dataset(args.dataset)

    dataset_key = args.dataset if args.dataset else dataset_name.split("-")[0]
    base_dataset_dir = os.path.join(project_root, "processed", dataset_name)

    train_csv = os.path.join(base_dataset_dir, dataset_key, "train.csv")
    test_csv = os.path.join(base_dataset_dir, dataset_key, "test.csv")
    if not os.path.exists(train_csv):
        train_csv = os.path.join(base_dataset_dir, "train.csv")
        test_csv = os.path.join(base_dataset_dir, "test.csv")

    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"train.csv not found for dataset {dataset_name}")

    train_items_by_user = build_train_interactions(train_csv)
    users = select_users(train_csv, test_csv if os.path.exists(test_csv) else None)

    user_ids, item_ids = load_interactions(train_csv)
    if os.path.exists(test_csv):
        test_user_ids, test_item_ids = load_interactions(test_csv)
        user_ids = np.concatenate([user_ids, test_user_ids])
        item_ids = np.concatenate([item_ids, test_item_ids])

    num_users = int(max(user_ids).item() + 1)
    num_items = int(max(item_ids).item() + 1)

    edge_index = build_edge_index(load_interactions(train_csv)[0], load_interactions(train_csv)[1], num_users).to(device)

    encoder = GraphEncoder(num_users, num_items).to(device)

    # Auto-detect and load checkpoint
    checkpoint_path = find_checkpoint(dataset_name, args.checkpoint, device)
    safe_load_model(encoder, checkpoint_path, device)
    encoder.eval()

    image_features, text_features = load_features(dataset_name, device)

    user_emb, item_emb = compute_embeddings(
        encoder,
        edge_index,
        visual_features=image_features,
        text_features=text_features,
    )

    # Sanity check on a small number of users
    print("\n" + "=" * 60)
    print("SANITY CHECK")
    print("=" * 60)
    sanity_users = users[: args.sample_users]
    sanity_recs = get_recommendations_for_users(
        sanity_users,
        user_emb,
        item_emb,
        train_items_by_user,
        args.topk,
        args.user_batch_size,
        device,
    )

    print("Sanity check passed")
    print_sample_recommendations(sanity_recs, sample_size=len(sanity_recs))

    # Full inference for all users
    print("\n" + "=" * 60)
    print("FULL INFERENCE")
    print("=" * 60)
    print(f"Running inference for {len(users)} users...")
    recommendations = get_recommendations_for_users(
        users,
        user_emb,
        item_emb,
        train_items_by_user,
        args.topk,
        args.user_batch_size,
        device,
    )

    output_dir = os.path.join(project_root, "results")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "recommendations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(recommendations, f, indent=2)

    print(f"[OK] Inference complete for {len(recommendations)} users")
    print(f"[OK] Results saved to: {output_path}")
    print("\nSample recommendations:")
    print_sample_recommendations(recommendations, sample_size=min(5, len(recommendations)))


if __name__ == "__main__":
    main()
