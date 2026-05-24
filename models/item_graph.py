import torch
import torch.nn.functional as F


class ItemGraphBuilder:
    def __init__(self, topk=10, batch_size=5000):
        """
        Args:
            topk: number of neighbors to keep
            batch_size: batch size for similarity computation to avoid OOM
        """
        self.topk = topk
        self.batch_size = batch_size

    def build_graph(self, item_emb):
        """
        Build item-item graph using cosine similarity (batch-wise to avoid OOM)
        
        Args:
            item_emb: [num_items, dim]
        
        Returns:
            edge_index: [2, num_edges]
            edge_weight: [num_edges]
        """

        # Step 1: Normalize embeddings
        item_emb = F.normalize(item_emb, dim=1)
        
        device = item_emb.device
        num_items = item_emb.size(0)

        # Step 2: Compute similarities in batches to avoid OOM
        all_rows = []
        all_cols = []
        all_weights = []
        
        for i in range(0, num_items, self.batch_size):
            batch_end = min(i + self.batch_size, num_items)
            batch_emb = item_emb[i:batch_end]  # [batch_size, dim]
            
            # Compute similarity between batch and all items
            sim_batch = torch.matmul(batch_emb, item_emb.T)  # [batch_size, num_items]
            
            # Remove self-similarity
            sim_batch[torch.arange(batch_end - i, device=device), torch.arange(i, batch_end, device=device)] = -1.0
            
            # Get top-k for each item in batch
            topk_values, topk_indices = torch.topk(sim_batch, self.topk, dim=1)
            
            # Convert to edge format
            batch_size_actual = batch_end - i
            rows = torch.arange(i, batch_end, device=device).unsqueeze(1).repeat(1, self.topk).flatten()
            cols = topk_indices.flatten()
            weights = topk_values.flatten()
            
            all_rows.append(rows)
            all_cols.append(cols)
            all_weights.append(weights)
        
        # Concatenate all batches
        rows = torch.cat(all_rows, dim=0)
        cols = torch.cat(all_cols, dim=0)
        weights = torch.cat(all_weights, dim=0)
        
        # Step 3: Build edge index
        edge_index = torch.stack([rows, cols], dim=0)

        return edge_index, weights