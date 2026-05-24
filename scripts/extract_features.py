import os
import json
import torch
import requests
import numpy as np
from PIL import Image
from io import BytesIO
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from torchvision import models, transforms
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# Feature Extraction Settings
# ---------------------------------------------------------

# Optimize CPU Threads
torch.set_num_threads(os.cpu_count() or 4)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INIT] Using device: {device}")

# Text Feature Extraction (BERT)
print("[INIT] Loading BERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
print("[INIT] Loading BERT model...")
text_model = AutoModel.from_pretrained('bert-base-uncased').to(device)
text_model.eval()
print("[INIT] BERT model loaded!")

# Image Feature Extraction (ResNet50)
print("[INIT] Loading ResNet50...")
image_model = models.resnet50(pretrained=True)
image_model = torch.nn.Sequential(*(list(image_model.children())[:-1])) # Remove classification layer
image_model.to(device)
image_model.eval()
print("[INIT] ResNet50 loaded!")

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def load_item_mapping(dataset_path):
    mapping_file = os.path.join(dataset_path, 'items.json')
    if not os.path.exists(mapping_file):
        raise FileNotFoundError(f"Mapping file not found: {mapping_file}")
        
    with open(mapping_file, 'r', encoding='utf-8') as f:
        item_mapping = json.load(f)
        
    sorted_items = sorted(item_mapping.items(), key=lambda x: x[1])
    ordered_asins = [item[0] for item in sorted_items]
    return ordered_asins, item_mapping

def load_metadata(meta_path, valid_asins_set):
    metadata_dict = {}
    
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        
    with open(meta_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                asin = obj.get('asin', obj.get('parent_asin'))
                
                if asin in valid_asins_set:
                    title = obj.get('title', '')
                    if isinstance(title, list): title = ' '.join(title)
                        
                    description = obj.get('description', '')
                    if isinstance(description, list): description = ' '.join(description)
                        
                    imageURL = obj.get('imageURL', obj.get('imageURLHighRes', obj.get('imUrl', '')))
                    if not imageURL and obj.get('images'):
                        img_list = obj.get('images')
                        if isinstance(img_list, list) and len(img_list) > 0:
                            val = img_list[0]
                            if isinstance(val, dict): imageURL = val.get('hi_res', val.get('large', ''))
                            elif isinstance(val, str): imageURL = val
                                
                    if isinstance(imageURL, list) and len(imageURL) > 0: imageURL = imageURL[0]
                    elif isinstance(imageURL, list): imageURL = ''
                        
                    metadata_dict[asin] = {
                        'title': title,
                        'description': description,
                        'imageURL': imageURL
                    }
            except json.JSONDecodeError:
                continue
                
    return metadata_dict

def extract_text_features(texts, batch_size=64):
    """Extract text features using BERT."""
    all_features = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Extracting text features"):
            batch_texts = texts[i:i + batch_size]
            # Max length reduced to 128 for significantly faster CPU BERT processing 
            # while retaining semantic quality of titles/descriptions.
            encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
            encoded = {k: v.to(device) for k, v in encoded.items()}
            
            outputs = text_model(**encoded)
            batch_features = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_features.append(batch_features)
            
    result = np.vstack(all_features)
    print(f"  ✓ Text features extracted: {result.shape}")
    return result

def _download_and_process_image(url):
    if not url: return None
    try:
        response = requests.get(url, timeout=3)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert('RGB')
        tensor = image_transforms(img).unsqueeze(0)
        return tensor
    except Exception:
        return None

def extract_image_features(image_urls, batch_size=64):
    """Extract image features using ResNet50."""
    feature_dim = 2048 
    num_items = len(image_urls)
    all_features = np.zeros((num_items, feature_dim), dtype=np.float32)
    
    # Thread pool for concurrent heavy HTTP requests downloading images
    with torch.no_grad(), ThreadPoolExecutor(max_workers=32) as executor:
        for i in tqdm(range(0, num_items, batch_size), desc="Extracting image features"):
            batch_urls = image_urls[i:i + batch_size]
            
            # Download concurrently
            futures = {executor.submit(_download_and_process_image, url): idx for idx, url in enumerate(batch_urls)}
            
            batch_tensors = []
            valid_indices = []
            
            for future in futures:
                tensor = future.result()
                if tensor is not None:
                    batch_tensors.append(tensor)
                    valid_indices.append(i + futures[future])
            
            if len(batch_tensors) > 0:
                batch_tensors = torch.cat(batch_tensors, dim=0).to(device)
                outputs = image_model(batch_tensors)
                outputs = outputs.squeeze(-1).squeeze(-1).cpu().numpy()
                
                for k, global_idx in enumerate(valid_indices):
                    all_features[global_idx] = outputs[k]
    
    print(f"  ✓ Image features extracted: {all_features.shape}")
    return all_features

def process_dataset(dataset_name, base_path):
    print(f"\n{'='*60}")
    print(f"FEATURE EXTRACTION: {dataset_name.upper()}")
    print(f"{'='*60}")
    
    data_dir = os.path.join(base_path, 'data', dataset_name)
    processed_dir = os.path.join(base_path, 'processed', dataset_name)
    
    # Find the actual processed directory (handles timestamped folders)
    if not os.path.exists(processed_dir):
        # Look for timestamped folder like "baby-20260409T111624Z-3-001"
        base_processed = os.path.join(base_path, 'processed')
        found = False
        for folder in os.listdir(base_processed):
            if folder.startswith(dataset_name):
                processed_dir = os.path.join(base_processed, folder, dataset_name)
                if os.path.exists(processed_dir):
                    found = True
                    break
        if not found:
            print(f"ERROR: Could not find processed data for {dataset_name}")
            return
    
    features_dir = os.path.join(base_path, 'features', dataset_name)
    os.makedirs(features_dir, exist_ok=True)
    print(f"Features directory: {features_dir}")
    
    text_feat_path = os.path.join(features_dir, 'text_features.npy')
    img_feat_path = os.path.join(features_dir, 'image_features.npy')
    
    # Check if features already exist
    if os.path.exists(text_feat_path) and os.path.exists(img_feat_path):
        print(f"✓ Features for {dataset_name} already exist. Loading...")
        text_f = np.load(text_feat_path, mmap_mode='r')
        img_f = np.load(img_feat_path, mmap_mode='r')
        print(f"  - Number of items: {len(text_f)}")
        print(f"  - Text features shape: {text_f.shape}")
        print(f"  - Image features shape: {img_f.shape}")
        return
        
    meta_file = os.path.join(data_dir, 'meta.jsonl')
    
    # STEP 1: Load item mapping
    try:
        ordered_asins, item_mapping = load_item_mapping(processed_dir)
        print(f"✓ Loaded item mapping: {len(ordered_asins)} items")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
        
    num_items = len(ordered_asins)
    
    # STEP 2: Load metadata
    valid_asins_set = set(ordered_asins)
    metadata_dict = load_metadata(meta_file, valid_asins_set)
    print(f"✓ Loaded metadata for {len(metadata_dict)} items")
    
    # STEP 3: Prepare text and image data
    texts = []
    image_urls = []
    
    for asin in ordered_asins:
        if asin in metadata_dict:
            title = metadata_dict[asin]['title']
            desc = metadata_dict[asin]['description']
            url = metadata_dict[asin]['imageURL']
            
            text_input = f"{title}. {desc}" if desc else title
            # Truncate string for fast memory mapping
            if len(text_input) > 2000: text_input = text_input[:2000]
        else:
            text_input = ""
            url = ""
            
        texts.append(text_input)
        image_urls.append(url)
    
    print(f"✓ Prepared {len(texts)} texts and {len(image_urls)} image URLs")
    
    # STEP 4: Extract text features
    if not os.path.exists(text_feat_path):
        print("\n[EXTRACTING TEXT FEATURES]")
        text_features = extract_text_features(texts)
        np.save(text_feat_path, text_features)
        print(f"✓ Saved text features to: {text_feat_path}")
    else:
        print("\n[LOADING EXISTING TEXT FEATURES]")
        text_features = np.load(text_feat_path)
        print(f"✓ Loaded text features: {text_features.shape}")
        
    # STEP 5: Extract image features
    if not os.path.exists(img_feat_path):
        print("\n[EXTRACTING IMAGE FEATURES]")
        image_features = extract_image_features(image_urls)
        np.save(img_feat_path, image_features)
        print(f"✓ Saved image features to: {img_feat_path}")
    else:
        print("\n[LOADING EXISTING IMAGE FEATURES]")
        image_features = np.load(img_feat_path)
        print(f"✓ Loaded image features: {image_features.shape}")
    
    # STEP 6: Validate and print summary
    print(f"\n{'='*60}")
    print(f"EXTRACTION SUMMARY: {dataset_name.upper()}")
    print(f"{'='*60}")
    print(f"  Number of items:       {num_items}")
    print(f"  Text features shape:   {text_features.shape}")
    print(f"  Image features shape:  {image_features.shape}")
    print(f"  Text features file:    {text_feat_path}")
    print(f"  Image features file:   {img_feat_path}")
    
    # STEP 8: Sanity check
    assert text_features.shape[0] == num_items, "Text features count mismatch!"
    assert image_features.shape[0] == num_items, "Image features count mismatch!"
    assert text_features.shape[1] > 0, "Text features dimension is 0!"
    assert image_features.shape[1] > 0, "Image features dimension is 0!"
    print("  ✓ All sanity checks passed!\n")

def main():
    base_proj_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    datasets = ['baby', 'sports', 'video']
    
    for ds in datasets:
        process_dataset(ds, base_proj_path)

if __name__ == "__main__":
    main()
