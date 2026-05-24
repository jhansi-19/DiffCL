import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from collections import defaultdict

def load_interactions(filepath):
    # Optimize memory & speed by directly parsing to lists first instead of DataFrame appends
    user_ids = []
    item_ids = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
        
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_lines, desc="Loading interactions"):
            try:
                obj = json.loads(line)
                uid = obj.get('reviewerID', obj.get('user_id'))
                iid = obj.get('asin', obj.get('parent_asin'))
                
                if uid and iid:
                    user_ids.append(uid)
                    item_ids.append(iid)
            except json.JSONDecodeError:
                continue
                
    return pd.DataFrame({'user_id': user_ids, 'item_id': item_ids})

def apply_5_core_filtering(df):
    """
    Highly optimized 5-core filtering for massive datasets (20M+ rows).
    Uses integer mapping and numpy arrays instead of slow string pandas mask filtering.
    """
    print("Mapping to integers for ultra-fast filtering...")
    # 1. Map strings to integers for lightning-fast array indexing
    users = df['user_id'].astype('category')
    items = df['item_id'].astype('category')
    
    uid_arr = users.cat.codes.values
    iid_arr = items.cat.codes.values
    
    num_users = len(users.cat.categories)
    num_items = len(items.cat.categories)
    
    # 2. Iterative filtering on fast numpy arrays
    iteration = 1
    # Keep track of active interactions
    active_mask = np.ones(len(uid_arr), dtype=bool)
    
    while True:
        # Count active degrees
        active_uids = uid_arr[active_mask]
        active_iids = iid_arr[active_mask]
        
        # Bincount is C-level aggregation, millions of times faster than pandas value_counts
        user_degrees = np.bincount(active_uids, minlength=num_users)
        item_degrees = np.bincount(active_iids, minlength=num_items)
        
        # Find who is invalid (< 5 interactions)
        invalid_users = user_degrees < 5
        invalid_items = item_degrees < 5
        
        # Check if any ACTIVE user/item is invalid
        # We only care about users/items that were previously active but now have <5
        # However, it's easier to just find the mask of interactions that are now invalid
        invalid_interactions_mask = invalid_users[uid_arr] | invalid_items[iid_arr]
        
        # The new active mask is interactions that were active AND are not invalid
        new_active_mask = active_mask & ~invalid_interactions_mask
        
        if np.array_equal(active_mask, new_active_mask):
            print(f"5-core filtering converged after {iteration} iterations.")
            break
            
        active_mask = new_active_mask
        iteration += 1
        print(f"Iteration {iteration}: {np.sum(active_mask)} interactions remaining.")

    # 3. Apply final mask back to pandas DataFrame
    return df[active_mask].copy()

def preprocess_dataset(dataset_name, base_path):
    print(f"\n{'='*50}")
    print(f"--- Processing {dataset_name} ---")
    print(f"{'='*50}")
    
    data_dir = os.path.join(base_path, 'data', dataset_name)
    processed_dir = os.path.join(base_path, 'processed', dataset_name)
    os.makedirs(processed_dir, exist_ok=True)
    
    reviews_file = os.path.join(data_dir, 'reviews.jsonl')
    meta_file = os.path.join(data_dir, 'meta.jsonl')
    
    if os.path.exists(os.path.join(processed_dir, 'test.csv')):
        print(f"Dataset {dataset_name} already fully processed. Skipping.")
        return
        
    if not os.path.exists(reviews_file):
        print(f"Reviews file not found: {reviews_file}")
        return

    interactions = load_interactions(reviews_file)
    if interactions.empty:
        print("No interactions found or missing keys!")
        return
        
    interactions.dropna(subset=['user_id', 'item_id'], inplace=True)
    
    print("Applying 5-core filtering...")
    filtered_interactions = apply_5_core_filtering(interactions)
    
    if filtered_interactions.empty:
        print("Data is empty after 5-core filtering!")
        return
    
    print("Encoding users and items...")
    unique_users = filtered_interactions['user_id'].unique()
    unique_items = filtered_interactions['item_id'].unique()
    
    user_to_idx = {user: i for i, user in enumerate(unique_users)}
    item_to_idx = {item: i for i, item in enumerate(unique_items)}
    
    filtered_interactions = filtered_interactions.copy()
    filtered_interactions.loc[:, 'user_idx'] = filtered_interactions['user_id'].map(user_to_idx)
    filtered_interactions.loc[:, 'item_idx'] = filtered_interactions['item_id'].map(item_to_idx)
    
    item_metadata = {}
    if os.path.exists(meta_file):
        with open(meta_file, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
            
        with open(meta_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="Loading metadata"):
                try:
                    obj = json.loads(line)
                    asin = obj.get('asin', obj.get('parent_asin'))
                    
                    if asin in item_to_idx:
                        title = obj.get('title', '')
                        if isinstance(title, list): title = ' '.join(title)
                            
                        description = obj.get('description', '')
                        if isinstance(description, list): description = ' '.join(description)
                            
                        imageURL = obj.get('imageURL', obj.get('imUrl', ''))
                        if not imageURL and obj.get('images'):
                            img_list = obj.get('images')
                            if isinstance(img_list, list) and len(img_list) > 0:
                                val = img_list[0]
                                if isinstance(val, dict): imageURL = val.get('hi_res', val.get('large', ''))
                                elif isinstance(val, str): imageURL = val
                        
                        if isinstance(imageURL, list) and len(imageURL) > 0: imageURL = imageURL[0]
                        elif isinstance(imageURL, list): imageURL = ''
                        
                        item_metadata[str(item_to_idx[asin])] = {
                            'title': title,
                            'description': description,
                            'imageURL': imageURL
                        }
                except json.JSONDecodeError:
                    continue

    print("Splitting data...")
    final_data = filtered_interactions[['user_idx', 'item_idx']].rename(
        columns={'user_idx': 'user_id', 'item_idx': 'item_id'}
    )
    
    test_ratio = 0.1
    val_ratio = 0.1
    train_val, test = train_test_split(final_data, test_size=test_ratio, random_state=42)
    val_size = len(final_data) * val_ratio / len(train_val)
    train, val = train_test_split(train_val, test_size=val_size, random_state=42)
    
    print("Saving processed files...")
    train.to_csv(os.path.join(processed_dir, 'train.csv'), index=False)
    val.to_csv(os.path.join(processed_dir, 'val.csv'), index=False)
    test.to_csv(os.path.join(processed_dir, 'test.csv'), index=False)
    
    with open(os.path.join(processed_dir, 'users.json'), 'w', encoding='utf-8') as f:
        json.dump(user_to_idx, f, indent=4)
        
    with open(os.path.join(processed_dir, 'items.json'), 'w', encoding='utf-8') as f:
        json.dump(item_to_idx, f, indent=4)
        
    with open(os.path.join(processed_dir, 'item_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(item_metadata, f, indent=4)
        
    total_users = len(user_to_idx)
    total_items = len(item_to_idx)
    total_interactions = len(filtered_interactions)
    
    print(f"\nDataset Statistics for '{dataset_name}':")
    print(f"total_users: {total_users}")
    print(f"total_items: {total_items}")
    print(f"total_interactions: {total_interactions}")
    print("-" * 50 + "\n")

if __name__ == "__main__":
    base_proj_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    datasets = ['baby', 'sports', 'video']
    
    for ds in datasets:
        preprocess_dataset(ds, base_proj_path)
