import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffCLLoss(nn.Module):
    def __init__(self, temperature=0.2, lambda_struct=0.5, lambda_sem=0.5):
        super().__init__()
        self.temperature = temperature
        self.lambda_struct = lambda_struct
        self.lambda_sem = lambda_sem

    # -------------------------
    # Instance-level contrast
    # -------------------------
    def instance_contrast(self, z1, z2):

        N = z1.size(0)

        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        reps = torch.cat([z1, z2], dim=0)  # (2N, D)

        sim = torch.matmul(reps, reps.T)

        mask = torch.eye(2 * N, device=z1.device).bool()
        sim = sim[~mask].view(2 * N, -1)

        positives = torch.sum(z1 * z2, dim=-1)
        positives = torch.cat([positives, positives], dim=0)

        logits = sim / self.temperature
        positives = positives / self.temperature

        labels = torch.zeros(2 * N).long().to(z1.device)

        logits = torch.cat([positives.unsqueeze(1), logits], dim=1)

        loss = F.cross_entropy(logits, labels)

        return loss

    # -------------------------
    # Structure-aware contrast
    # -------------------------
    def structure_contrast(self, z, adj):

        z = F.normalize(z, dim=1)

        sim = torch.matmul(z, z.T)

        pos_mask = adj > 0  # neighbors

        pos_sim = sim[pos_mask]
        all_sim = sim.view(-1)

        loss = -torch.log(
            torch.exp(pos_sim / self.temperature).sum() /
            torch.exp(all_sim / self.temperature).sum()
        )

        return loss

    # -------------------------
    # Semantic (multimodal) contrast
    # -------------------------
    def semantic_contrast(self, item_emb, text_emb, image_emb):

        item_emb = F.normalize(item_emb, dim=1)
        text_emb = F.normalize(text_emb, dim=1)
        image_emb = F.normalize(image_emb, dim=1)

        sim_text = torch.sum(item_emb * text_emb, dim=1)
        sim_image = torch.sum(item_emb * image_emb, dim=1)

        loss_text = -torch.log(torch.exp(sim_text).mean())
        loss_image = -torch.log(torch.exp(sim_image).mean())

        return loss_text + loss_image

    # -------------------------
    # Total loss
    # -------------------------
    def forward(
        self,
        z1,
        z2,
        item_emb,
        adj_matrix=None,
        text_proj=None,
        image_proj=None
    ):

        # 1. Instance contrast
        loss_inst = self.instance_contrast(z1, z2)

        # 2. Structure contrast (after Step 6)
        loss_struct = 0
        if adj_matrix is not None:
            loss_struct = self.structure_contrast(item_emb, adj_matrix)

        # 3. Semantic contrast (after Step 7)
        loss_sem = 0
        if text_proj is not None and image_proj is not None:
            loss_sem = self.semantic_contrast(item_emb, text_proj, image_proj)

        total_loss = (
            loss_inst
            + self.lambda_struct * loss_struct
            + self.lambda_sem * loss_sem
        )

        return total_loss