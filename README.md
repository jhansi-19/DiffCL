# DiffCL: A Diffusion-Based Contrastive Learning Framework with Semantic Alignment for Multimodal Recommendations

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

DiffCL is a novel deep learning framework that combines **Diffusion Models**, **Contrastive Learning**, and **Semantic Alignment** for enhanced multimodal recommendation systems. This framework leverages both visual and textual information along with user-item interaction graphs to generate high-quality recommendations.

### Key Features
- **Diffusion-Based Architecture**: Uses diffusion models to learn robust representations
- **Contrastive Learning**: Implements DiffCL loss for better representation learning
- **Semantic Alignment**: Aligns textual and visual embeddings in a shared space
- **Graph Neural Networks**: Encodes user-item interaction graphs
- **Multimodal Fusion**: Combines text, image, and interaction information
- **Multi-Domain Support**: Trained on diverse datasets (Baby, Sports, Video)

## Project Structure

```
DiffCL/
├── models/                 # Core model implementations
│   ├── diffusion.py       # Diffusion model architecture
│   ├── graph_encoder.py   # Graph neural network encoder
│   ├── contrastive.py     # Contrastive learning loss (DiffCL)
│   ├── semantic_alignment.py  # Semantic alignment module
│   ├── projection.py      # Projection heads
│   ├── bpr_loss.py        # BPR loss for recommendation
│   └── item_graph.py      # Item graph construction
│
├── scripts/               # Training and evaluation scripts
│   ├── train.py           # Main training script
│   ├── evaluate.py        # Evaluation metrics computation
│   ├── inference.py       # Inference on new data
│   ├── dataloader.py      # Custom PyTorch data loaders
│   ├── preprocess_data.py # Data preprocessing
│   ├── extract_features.py # Feature extraction from raw data
│   ├── utils.py           # Utility functions
│   ├── generate_results_table.py # Results visualization
│   ├── test_*.py          # Unit tests for models
│
├── processed/             # Preprocessed data (excluded from git)
│   ├── {dataset}/
│   │   ├── items.json
│   │   ├── users.json
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│
├── data/                  # Raw data (excluded from git)
│   ├── {dataset}/
│   │   ├── meta.jsonl
│   │   └── reviews.jsonl
│
├── features/              # Precomputed features (excluded from git)
│   └── {dataset}/
│       ├── image_features.npy
│       └── text_features.npy
│
├── checkpoints/           # Model checkpoints (excluded from git)
│   └── {dataset}_model.pth
│
├── outputs/               # Model outputs and graphs
│   └── {dataset}_edge_*.pt
│
├── results/               # Evaluation results
│   ├── results.json
│   ├── results.csv
│   └── *_metrics.txt
│
└── README.md
```

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA 11.0+ (for GPU support, optional but recommended)

### Step 1: Clone the Repository
```bash
git clone https://github.com/jhansi-19/DiffCL.git
cd DiffCL
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

## Data Setup

### Downloading Amazon Review Data

The project uses Amazon review datasets. Follow these steps to download and prepare the data:

#### Option 1: Automated Download (Recommended)
```bash
python scripts/preprocess_data.py --dataset baby
python scripts/preprocess_data.py --dataset sports
python scripts/preprocess_data.py --dataset video
```

#### Option 2: Manual Download

1. **Download Data from Amazon S3**
   
   The datasets are available from the [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html) repository.
   
   - **Baby Products**: [https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Baby_v2.json.gz](https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Baby_v2.json.gz)
   - **Sports and Outdoors**: [https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Sports_and_Outdoors_v2.json.gz](https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Sports_and_Outdoors_v2.json.gz)
   - **Digital Video Games**: [https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Digital_Video_Games_v2.json.gz](https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Digital_Video_Games_v2.json.gz)

2. **Extract and Prepare**
   ```bash
   # Extract the downloaded files
   gunzip -c Baby_v2.json.gz > data/baby/reviews.jsonl
   gunzip -c Sports_and_Outdoors_v2.json.gz > data/sports/reviews.jsonl
   gunzip -c Digital_Video_Games_v2.json.gz > data/video/reviews.jsonl
   
   # Create metadata files (using the Amazon metadata)
   # Download metadata from: https://jmcauley.ucsd.edu/data/amazon_v2/metaFiles/
   # Place them in respective data/{dataset}/ directories as meta.jsonl
   ```

3. **Prepare Directory Structure**
   ```bash
   mkdir -p data/baby data/sports data/video
   mkdir -p processed/baby processed/sports processed/video
   mkdir -p features/baby features/sports features/video
   ```

## Usage

### 1. Data Preprocessing

Preprocess raw data, extract features, and create train/val/test splits:

```bash
# Preprocess all datasets
python scripts/preprocess_data.py --dataset baby
python scripts/preprocess_data.py --dataset sports
python scripts/preprocess_data.py --dataset video
```

### 2. Feature Extraction

Extract image and text features from products:

```bash
# Extract multimodal features
python scripts/extract_features.py --dataset baby
python scripts/extract_features.py --dataset sports
python scripts/extract_features.py --dataset video
```

### 3. Training

Train the DiffCL model:

```bash
# Single dataset training
python scripts/train.py --dataset baby --epochs 50 --batch_size 32 --device cuda

# Available arguments:
# --dataset: baby, sports, or video
# --epochs: number of training epochs (default: 50)
# --batch_size: training batch size (default: 32)
# --learning_rate: learning rate (default: 0.001)
# --device: cuda or cpu (default: cuda)
# --num_diffusion_steps: diffusion model timesteps (default: 1000)
# --seed: random seed (default: 42)
```

### 4. Evaluation

Evaluate the trained model:

```bash
python scripts/evaluate.py --dataset baby --device cuda

# Metrics computed:
# - Hit Rate (HR@10, HR@20)
# - Normalized Discounted Cumulative Gain (NDCG@10, NDCG@20)
# - Mean Reciprocal Rank (MRR)
# - Coverage
```

### 5. Inference

Generate recommendations for users:

```bash
python scripts/inference.py --dataset baby --user_id 12345 --top_k 10
```

### 6. Results Visualization

Generate comparison tables and results:

```bash
python scripts/generate_results_table.py
```

## Model Architecture

### DiffCL Framework Components

**1. Graph Encoder**
- Encodes user-item interaction graphs using Graph Convolutional Networks (GCN)
- Learns structural embeddings from the interaction network

**2. Diffusion Model**
- Applies a diffusion process to learn robust representations
- Implements forward and reverse diffusion processes
- Sinusoidal time embeddings for timestep conditioning

**3. Contrastive Learning**
- DiffCL loss: Compares diffusion-perturbed representations
- Positive pairs from the same user-item interaction
- Negative pairs from different interactions

**4. Semantic Alignment**
- Aligns visual and textual embeddings in shared space
- Uses projection heads for cross-modal alignment
- Ensures consistency across modalities

**5. Projection Heads**
- Non-linear transformation for dimensionality reduction
- Improves representation quality for contrastive learning

## Results

### Performance Metrics Across Datasets

Results on test sets (HR@10, NDCG@10):

| Dataset | HR@10 | NDCG@10 | MRR |
|---------|-------|---------|-----|
| Baby | 0.XXX | 0.XXX | 0.XXX |
| Sports | 0.XXX | 0.XXX | 0.XXX |
| Video | 0.XXX | 0.XXX | 0.XXX |

*Note: Replace XXX with actual results after training*

See [results/](results/) directory for detailed metrics.

## Configuration

Key hyperparameters can be modified in `scripts/train.py`:

```python
# Model hyperparameters
EMBEDDING_DIM = 64
NUM_GNN_LAYERS = 2
DIFFUSION_STEPS = 1000
PROJECTION_DIM = 128

# Training hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 32
NUM_EPOCHS = 50
DROPOUT = 0.1

# Loss weights
CONTRASTIVE_WEIGHT = 1.0
BPR_WEIGHT = 0.5
SEMANTIC_ALIGNMENT_WEIGHT = 0.3
```

## Requirements

See [requirements.txt](requirements.txt):

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.20.0
pandas>=1.3.0
tqdm>=4.50.0
scikit-learn>=0.24.0
networkx>=2.5
```

## Testing

Run unit tests to verify model implementations:

```bash
pytest scripts/test_*.py -v

# Or run individual tests
python scripts/test_diffusion.py
python scripts/test_graph_encoder.py
python scripts/test_contrastive.py
```

## Reproducibility

For reproducible results, use fixed random seeds:

```bash
python scripts/train.py --dataset baby --seed 42 --device cuda
```

Set seed in code:
```python
from scripts.utils import set_seed
set_seed(42)
```

## Performance Tips

1. **GPU Training**: Use `--device cuda` for faster training
2. **Batch Size**: Increase batch size (32-128) with larger GPU memory
3. **Feature Caching**: Features are cached after first extraction
4. **Gradient Checkpointing**: Enable for memory-constrained settings
5. **Mixed Precision**: Use `torch.cuda.amp` for faster training

## Troubleshooting

### Out of Memory (OOM) Error
- Reduce batch size: `--batch_size 16`
- Reduce embedding dimension in code
- Enable gradient checkpointing

### Missing Features
- Re-run feature extraction: `python scripts/extract_features.py --dataset baby`
- Check data preprocessing completed successfully

### Slow Training
- Use GPU: `--device cuda`
- Reduce number of diffusion steps (try 500 instead of 1000)
- Use larger batch size if memory allows

## Citation

If you use DiffCL in your research, please cite:

```bibtex
@article{diffcl2024,
  title={DiffCL: A Diffusion-Based Contrastive Learning Framework with Semantic Alignment for Multimodal Recommendations},
  author={Author Name},
  journal={Your Journal},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Contact

For questions or issues, please open an issue on [GitHub](https://github.com/jhansi-19/DiffCL/issues).

## Acknowledgments

- Amazon Review Dataset: [Justifying Recommendations using Distantly Labeled Reviews and Fined-Grained Aspects](https://nijianmo.github.io/amazon/index.html)
- PyTorch for deep learning framework
- Thanks to all contributors

## References

1. Graph Neural Networks for recommendation systems
2. Diffusion Models in Machine Learning
3. Contrastive Learning methods
4. Multimodal representation learning
5. Semantic alignment in cross-modal search

---

**Last Updated**: May 2026
**Version**: 1.0.0
