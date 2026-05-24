import torch
import torch.nn as nn

class SemanticAlignment(nn.Module):
    """
    Semantic Alignment Module for DiffCL.
    Aligns the distributions (mean and standard deviation) of multimodal embeddings
    (visual and textual) with the collaborative (ID) embeddings.
    """
    def __init__(self):
        super(SemanticAlignment, self).__init__()

    def compute_mean_std(self, embeddings):
        """
        Computes the mean and standard deviation of the input embeddings.
        
        Args:
            embeddings (torch.Tensor): Tensor of shape (num_items, embed_dim)
            
        Returns:
            mean (torch.Tensor): Mean across the item dimension
            std (torch.Tensor): Standard deviation across the item dimension
        """
        # Calculate mean along the item dimension (dim=0)
        mean = embeddings.mean(dim=0)
        # Calculate standard deviation along the item dimension (dim=0)
        # Adding a small epsilon for numerical stability if needed, 
        # though torch.std handles standard cases well.
        std = embeddings.std(dim=0, unbiased=False)
        return mean, std

    def compute_alignment_loss(self, E_id, E_v, E_t):
        """
        Computes the alignment loss between ID embeddings and multimodal embeddings.
        The loss is the sum of L2 norms of the differences between means and stds.
        
        Args:
            E_id (torch.Tensor): ID embeddings (num_items, embed_dim)
            E_v (torch.Tensor): Visual embeddings (num_items, embed_dim)
            E_t (torch.Tensor): Text embeddings (num_items, embed_dim)
            
        Returns:
            loss (torch.Tensor): Scalar alignment loss
        """
        mu_id, sigma_id = self.compute_mean_std(E_id)
        mu_v, sigma_v = self.compute_mean_std(E_v)
        mu_t, sigma_t = self.compute_mean_std(E_t)

        # Calculate L2 norms of the differences (p=2)
        loss_mu_v = torch.norm(mu_id - mu_v, p=2)
        loss_sigma_v = torch.norm(sigma_id - sigma_v, p=2)
        loss_mu_t = torch.norm(mu_id - mu_t, p=2)
        loss_sigma_t = torch.norm(sigma_id - sigma_t, p=2)

        # Total alignment loss
        total_loss = loss_mu_v + loss_sigma_v + loss_mu_t + loss_sigma_t
        return total_loss

    def forward(self, E_id, E_v, E_t):
        """
        Forward pass to compute the semantic alignment loss.
        
        Args:
            E_id (torch.Tensor): ID embeddings (num_items, embed_dim)
            E_v (torch.Tensor): Visual embeddings (num_items, embed_dim)
            E_t (torch.Tensor): Text embeddings (num_items, embed_dim)
            
        Returns:
            alignment_loss (torch.Tensor): Scalar loss value
        """
        alignment_loss = self.compute_alignment_loss(E_id, E_v, E_t)
        return alignment_loss

if __name__ == "__main__":
    num_items = 100
    embed_dim = 64

    # Generate random tensors for testing
    E_id = torch.randn(num_items, embed_dim)
    E_v = torch.randn(num_items, embed_dim)
    E_t = torch.randn(num_items, embed_dim)

    # Initialize the Semantic Alignment module
    align = SemanticAlignment()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    align = align.to(device)
    E_id = E_id.to(device)
    E_v = E_v.to(device)
    E_t = E_t.to(device)

    # Compute loss
    loss = align(E_id, E_v, E_t)

    print("Semantic Alignment Loss:", loss.item())
