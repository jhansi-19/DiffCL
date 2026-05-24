import torch
import numpy as np
import random
import os

def set_seed(seed=42):
    """
    Set fixed random seed for reproducibility across PyTorch, NumPy, and Python random.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Seed set to {seed}")

def get_device():
    """
    Returns the appropriate device (CUDA or CPU).
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    return device

def save_model(model_dict, path):
    """
    Saves the state dictionaries of all models.
    model_dict: dictionary mapping model names to nn.Module objects.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state_dicts = {name: model.state_dict() for name, model in model_dict.items()}
    torch.save(state_dicts, path)
    print(f"Models saved successfully to {path}")

def load_model(model_dict, path, device):
    """
    Loads state dictionaries into the corresponding models.
    """
    if os.path.exists(path):
        state_dicts = torch.load(path, map_location=device)
        for name, model in model_dict.items():
            if name in state_dicts:
                model.load_state_dict(state_dicts[name])
        print(f"Models loaded successfully from {path}")
    else:
        print(f"Checkpoint not found at {path}")
