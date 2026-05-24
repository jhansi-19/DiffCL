import torch
import os
import sys

# Add parent directory to path to import models
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.item_graph import ItemGraphBuilder


def main():
    # Setup GPU/CPU device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n===== USING DEVICE: {device} =====")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")

    print("===== BUILDING ITEM-ITEM GRAPHS (FULL DATASET) =====\n")

    datasets = ["baby", "sports", "video"]

    graph_builder = ItemGraphBuilder(topk=10)

    processed_count = 0
    
    for dataset in datasets:
        print(f"\nProcessing dataset: {dataset}")

        emb_path = os.path.join(project_root, "processed", f"{dataset}_item_emb.pt")

        if not os.path.exists(emb_path):
            print(f"  ⚠️  Embeddings not found for {dataset}, skipping...")
            continue

        item_emb = torch.load(emb_path)
        print(f"  Loaded item embeddings: {item_emb.shape}")
        
        # Move to GPU
        item_emb = item_emb.to(device)

        # Build graph (full dataset, no subsetting)
        print("  Building item-item similarity graph...")
        edge_index, edge_weight = graph_builder.build_graph(item_emb)

        print("  ✓ Graph Built Successfully!")
        print(f"    Edge Index Shape: {edge_index.shape}")
        print(f"    Edge Weight Shape: {edge_weight.shape}")
        print(f"    Number of edges: {edge_index.shape[1]}")

        # Save outputs
        output_dir = os.path.join(project_root, "outputs")
        os.makedirs(output_dir, exist_ok=True)

        torch.save(edge_index.cpu(), os.path.join(output_dir, f"{dataset}_edge_index.pt"))
        torch.save(edge_weight.cpu(), os.path.join(output_dir, f"{dataset}_edge_weight.pt"))

        print(f"  ✓ {dataset} graph saved to outputs/")
        processed_count += 1

    print(f"\n✓ Item graph building completed! ({processed_count} datasets processed)")


if __name__ == "__main__":
    main()