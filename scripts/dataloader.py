import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from collections import defaultdict
import random

class DiffCLDataset(Dataset):
    """
    PyTorch Dataset for DiffCL training.
    Provides (user, positive_item, negative_item) triplets.
    """
    def __init__(self, dataset_path, num_items):
        """
        Args:
            dataset_path (str): Path to the train.csv file
            num_items (int): Total number of items in the dataset (for negative sampling)
        """
        self.num_items = num_items
        
        # Load interaction data
        self.df = pd.read_csv(dataset_path)
        self.users = self.df['user_id'].values
        self.items = self.df['item_id'].values
        
        # Build user-item interaction dictionary for fast lookup
        self.user_interacted_items = defaultdict(set)
        for u, i in zip(self.users, self.items):
            self.user_interacted_items[u].add(i)
            
    def __len__(self):
        return len(self.users)
        
    def __getitem__(self, idx):
        user = self.users[idx]
        pos_item = self.items[idx]
        
        # Negative sampling: randomly sample one negative item not interacted by the user
        neg_item = random.randrange(self.num_items)
        while neg_item in self.user_interacted_items[user]:
            neg_item = random.randrange(self.num_items)
            
        return torch.tensor(user, dtype=torch.long), \
               torch.tensor(pos_item, dtype=torch.long), \
               torch.tensor(neg_item, dtype=torch.long)

def get_dataloader(dataset_path, num_items, batch_size=1024, shuffle=True, num_workers=2):
    """
    Creates and returns a DataLoader for the DiffCLDataset.
    """
    dataset = DiffCLDataset(dataset_path, num_items)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader
