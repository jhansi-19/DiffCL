import torch
import torch.nn as nn
import torch.nn.functional as F

class BPRLoss(nn.Module):
    """
    Bayesian Personalized Ranking (BPR) Loss module.
    Optimizes for the user to prefer positive items over negative items.
    """
    def __init__(self):
        super(BPRLoss, self).__init__()

    def forward(self, user_embeddings, pos_item_embeddings, neg_item_embeddings):
        """
        Forward pass for computing the BPR loss.
        
        Args:
            user_embeddings (torch.Tensor): Tensor of shape (batch_size, embed_dim)
            pos_item_embeddings (torch.Tensor): Tensor of shape (batch_size, embed_dim)
            neg_item_embeddings (torch.Tensor): Tensor of shape (batch_size, embed_dim)
            
        Returns:
            loss (torch.Tensor): Scalar value averaged over the batch
        """
        # Calculate scores as dot products
        # Using element-wise multiplication sum across the embedded dimension
        score_pos = torch.sum(user_embeddings * pos_item_embeddings, dim=1)
        score_neg = torch.sum(user_embeddings * neg_item_embeddings, dim=1)

        # Compute BPR loss using logsigmoid for numerical stability
        # We want to maximize (score_pos - score_neg), which means
        # minimizing -log(sigmoid(score_pos - score_neg)).
        loss = -F.logsigmoid(score_pos - score_neg)

        # Return the mean loss across the batch
        return torch.mean(loss)

if __name__ == "__main__":
    batch_size = 32
    embed_dim = 64

    # Generate random tensors for testing
    user = torch.randn(batch_size, embed_dim)
    pos = torch.randn(batch_size, embed_dim)
    neg = torch.randn(batch_size, embed_dim)

    # Initialize the BPR Loss module
    bpr = BPRLoss()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpr = bpr.to(device)
    user = user.to(device)
    pos = pos.to(device)
    neg = neg.to(device)

    # Compute loss
    loss = bpr(user, pos, neg)

    print("BPR Loss:", loss.item())
