import os
import argparse
import logging

# Suppress GDAL warnings (Must be done before rasterio import)
os.environ['CPL_LOG'] = 'NUL' 
os.environ['CPL_LOG_ERRORS'] = '0'

import pandas as pd
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
from functools import partial
import re

from src.config import cfg
from src.data_loader import SentinelLoader, GroundTruthLoader
from src.preprocessing import create_patch_index
from src.model import CropClassifier
from src.utils import save_geotiff

def discover_tiles(sentinel_loader, years):
    """
    Scans the raw directory to find unique tile IDs.
    Assumes filenames contain 'early', 'peak', 'harvest'.
    Returns a dict: { (tile_id, year): [path_early, path_peak, path_harvest] }
    """
    mapping = {}
    
    # Heuristic: Find all files
    all_files = []
    for root, dirs, files in os.walk(sentinel_loader.raw_dir):
        for f in files:
            if f.lower().endswith('.tif'):
                all_files.append(os.path.join(root, f))
    
    print(f"DEBUG: Found {len(all_files)} TIFF files in {sentinel_loader.raw_dir}")
    if len(all_files) > 0:
        print(f"DEBUG: First 5 files: {all_files[:5]}")

    # Regex to capture content around timestamps
    # Expected: "ZoneA_2019_Early.tif" -> ID="ZoneA"
    # Or "2019_ZoneA_Early.tif"
    
    # We Iterate known years
    for y in years:
        # Filter files for this year
        year_files = [f for f in all_files if str(y) in os.path.basename(f)]
        # print(f"DEBUG: Year {y} has {len(year_files)} files.")
        
        stems = {}
        
        for f in year_files:
            fname = os.path.basename(f).lower()
            ts = None
            if 'early' in fname: ts = 'early'
            elif 'peak' in fname: ts = 'peak'
            elif 'harvest' in fname: ts = 'harvest'
            
            if ts:
                # Remove timestamp and year, normalize underscores
                stem = fname.replace('.tif', '').replace(ts, '').replace(str(y), '')
                # Also remove T1, T2, T3 which seem to be associated with timestamps
                stem = re.sub(r't[1-3]', '', stem)
                # normalize repeated underscores
                stem = re.sub(r'_+', '_', stem).strip(' _-')
                
                if stem not in stems: stems[stem] = {}
                stems[stem][ts] = f
                # print(f"DEBUG: File {fname} -> Stem: {stem}")
        
        # Verify triplets
        print(f"DEBUG: Stems for {y}: {list(stems.keys())}")
        for stem, found_ts in stems.items():
            if len(found_ts) == 3:
                # Valid triplet
                tid = stem
                mapping[(tid, y)] = [found_ts['early'], found_ts['peak'], found_ts['harvest']]
            else:
                 # Debug incomplete sets
                 print(f"DEBUG: Incomplete {stem}: Found {found_ts.keys()}")
                 pass
                
    return mapping

def load_data_and_masks(tile_configs):
    """
    Returns configs with PATHS to masks, not arrays.
    """
    gtl = GroundTruthLoader()
    # Path to Sugarcane GT
    sug_path = gtl.sugarcane_path
    
    final_configs = []
    
    for (tid, year), paths in tile_configs.items():
        # Resolve Rice Path
        # GroundTruthLoader logic needs to retrieve path, not array.
        # We need to expose a method in GTL like `get_rice_path` or peek.
        # For now, duplicate logic or modify GTL.
        # Let's modify GTL usage: use `get_rice_mask` but extracting path?
        # Actually `get_rice_mask` computes union of 3 files.
        # We can't pass 3 paths easily to `process_tile_stack` without change.
        # Simple fix: For Rice, since it's small (per district/year), we CAN load it or save a temp union file.
        # But wait, Rice is likely small enough? 
        # Or we skip Rice logic for now if it's complex?
        # "Rice ground truth is total of 6 files". That's small.
        # We should generate a union-ed TIFF on disk once?
        # OR: Just pass the directory and year to process_tile_stack and let it handle?
        # Let's pass `None` for now if we can't easily resolve.
        # Better: Implementation of `get_rice_path` that creates a temporary combined file?
        
        # Assumption: We pass the directory and let preprocessing handle? No.
        # Let's assume we skip Rice optimization for a moment to fix Sugarcane (the blocker).
        # We will pass `None` for Rice path unless we quickly implement a getter.
        
        # Re-using the manual lookup from GTL here:
        r_path = None
        if year in [2020, 2022]:
            # We need to merge autumn/summer/winter. 
            # Doing this on-the-fly per tile window is hard (need to read 3 files).
            # We'll skip Rice in this refactor to ensure Sugarcane works, or just pass None.
            # Ideally: pre-process rice to `rice_{year}.tif`
            pass
            
        final_configs.append({
            'id': tid,
            'year': year,
            'sentinel': paths,
            'sugarcane_path': sug_path,
            'rice_path': None # Rice temporarily disabled in 'prep' to fix crash
        })
        
    return final_configs

def load_balanced_dataset(csv_path, sentinel_loader):
    df = pd.read_csv(csv_path)
    print(f"Total Patches: {len(df)}")
    
    # Balance
    sug = df[df['n_sugarcane'] > 0]
    rice = df[df['n_rice'] > 0]
    bg = df[(df['n_sugarcane'] == 0) & (df['n_rice'] == 0)]
    
    # Strategy: Max out crops, sample BG
    if len(sug) + len(rice) == 0:
        print("No crops found. Using partial BG.")
        sampled_df = bg.head(1000)
    else:
        n_crop = len(sug) + len(rice)
        # 1:1 Ratio to minimize background dominance
        n_bg = min(len(bg), n_crop * 1) 
        if n_bg > 0:
            bg = bg.sample(n_bg, random_state=42)
        
        sampled_df = pd.concat([sug, rice, bg]).sample(frac=1, random_state=42)

    # Memory Optimization: Pixel Subsampling (Striding)
    # Increased limit as per user request ("more data")
    if len(sampled_df) > 8000:
         sampled_df = sampled_df.sample(n=8000, random_state=42)
    
    print(f"Training on {len(sampled_df)} patches with Pixel Stride.")
    STRIDE = 20 # Denser sampling (was 20)
    
    # Load Pixels
    from rasterio.windows import Window
    from rasterio.warp import reproject, Resampling
    
    X_out, y_out = [], []
    
    gt_loader = GroundTruthLoader()
    sug_path = gt_loader.sugarcane_path
    
    # Iterate by Tile/Year to optimize file opening
    for (tid, year), group in tqdm(sampled_df.groupby(['tile_id', 'year']), desc="Loading Batches"):
        # Load Images
        stack_imgs = sentinel_loader.load_stack(tid, year) 
        if any(d is None for d in stack_imgs): continue
        
        ref = stack_imgs[0]
        width = ref.width
        height = ref.height
        
        # Pre-load Mask (Full Tile Reprojection)
        mask_sug = None
        mask_rice = None
        
        # Helper inline (since main doesn't import load_warped_mask from preproc easily without refactor)
        def load_warped_mask(gt_path, refr):
             if not gt_path: return None
             with rasterio.open(gt_path) as src:
                 dest = np.zeros((refr.height, refr.width), dtype=np.uint8)
                 reproject(
                    source=rasterio.band(src, 1),
                    destination=dest,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=refr.transform,
                    dst_crs=refr.crs,
                    resampling=Resampling.nearest
                 )
                 return dest

        if sug_path:
             mask_sug = load_warped_mask(sug_path, ref)
             
        # Rice
        rice_paths = gt_loader.get_rice_paths(year)
        if rice_paths:
             mask_rice = np.zeros((height, width), dtype=np.uint8)
             for rp in rice_paths:
                 rm = load_warped_mask(rp, ref)
                 if rm is not None:
                     mask_rice = np.maximum(mask_rice, rm)
        
        try:
            for _, row in group.iterrows():
                c, r = row['col_off'], row['row_off']
                w, h = 128, 128
                window = Window(c, r, w, h)
                
                # Check bands valid
                pixel_stack = []
                valid = True
                try:
                    for src in stack_imgs:
                        b = src.read(window=window)
                        if b.shape[0] != 6: pass
                        if b.shape[1] != h or b.shape[2] != w: 
                            valid=False; break
                        pixel_stack.append(b)
                except rasterio.errors.RasterioIOError as e:
                    print(f"Skipping corrupt tile/window {tid} {year}: {e}")
                    valid = False
                    break
                except Exception as e:
                    print(f"Error reading window: {e}")
                    valid = False
                    break
                
                if not valid: continue
                
                # (18, 128, 128)
                full_stack = np.concatenate(pixel_stack, axis=0)
                
                # Labels
                patch_y = np.zeros((h, w), dtype=np.uint8)
                
                if mask_sug is not None:
                    # Slice
                    if r+h <= height and c+w <= width:
                        sub_s = mask_sug[r:r+h, c:c+w]
                        patch_y[sub_s == 1] = 1
                
                if mask_rice is not None:
                    # Slice
                    if r+h <= height and c+w <= width:
                        sub_r = mask_rice[r:r+h, c:c+w]
                        patch_y[sub_r == 1] = 2
                
                # Flatten
                X_p = full_stack.reshape(full_stack.shape[0], -1).T
                y_p = patch_y.reshape(-1)
                
                # Apply Subsampling
                X_p = X_p[::STRIDE]
                y_p = y_p[::STRIDE]
                
                X_out.append(X_p)
                y_out.append(y_p)
        
        finally:
            for s in stack_imgs: s.close()

    if not X_out:
        return np.array([]), np.array([])
        
    return np.concatenate(X_out), np.concatenate(y_out)

def train_and_evaluate(X_train, y_train):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    
    # Split for internal validation
    X_t, X_v, y_t, y_v = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # User requested: "varied penalties", "train for more epochs"
    # We fix depth/trees to reasonable values and vary weights.
    # Weights: {0:BG, 1:Sug, 2:Rice}
    
    configs = [
        # 1. Balanced (Auto-calculated, roughly 1:60:60). Max Recall, low Precision.
        {'name': 'Penalty_Balanced', 'n_est': 300, 'depth': 12, 'weights': 'balanced'},
        
        # 2. Moderate (1:20:20). Better Precision, good Recall.
        {'name': 'Penalty_Moderate_20', 'n_est': 300, 'depth': 12, 'weights': {0:1, 1:20, 2:20}},
        
        # 3. Conservative (1:10:10). Max Precision (reduces overprediction).
        {'name': 'Penalty_Conservative_10', 'n_est': 300, 'depth': 12, 'weights': {0:1, 1:10, 2:10}},
    ]
    
    best_f1 = 0
    best_model_path = None
    
    for cfg_model in configs:
        print(f"\n--- Training Model: {cfg_model['name']} ---")
        param_str = f"Trees={cfg_model['n_est']}, Depth={cfg_model['depth']}, Weights={cfg_model['weights']}"
        print(f"Params: {param_str}")
        
        model = CropClassifier(use_gpu=True)
        model.init_model(n_estimators=cfg_model['n_est'], max_depth=cfg_model['depth'])
        
        model.train(X_t, y_t, class_weight=cfg_model['weights'])
        
        # Evaluate
        preds = model.predict(X_v)
        acc = accuracy_score(y_v, preds)
        
        print(f"Validation Accuracy: {acc:.4f}")
        # Use Weighted Avg F1 logic to decide best model? 
        # Actually user wants to fix overprediction (Precision).
        report = classification_report(y_v, preds, labels=[0, 1, 2], target_names=['Background', 'Sugarcane', 'Rice'], output_dict=True)
        print(classification_report(y_v, preds, labels=[0, 1, 2], target_names=['Background', 'Sugarcane', 'Rice']))
        
        # Metric for selection: Macro F1 or Sugarcane Precision?
        # Let's use Macro F1.
        current_score = report['macro avg']['f1-score']
        
        # Save
        out_name = f"model_{cfg_model['name']}.joblib"
        out_path = os.path.join(cfg.paths['processed'], out_name)
        model.save(out_path)
        print(f"Saved to {out_name} (Macro F1: {current_score:.4f})")
        
        if current_score > best_f1:
            best_f1 = current_score
            best_model_path = out_path
            
    # Copy best model to default 'model.joblib' for evaluate.py
    import shutil
    default_path = os.path.join(cfg.paths['processed'], 'model.joblib')
    if best_model_path:
        shutil.copy(best_model_path, default_path)
        print(f"\nBest Model ({best_f1:.4f}) copied to model.joblib")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='train', choices=['prep', 'train', 'full'])
    args = parser.parse_args()
    
    sl = SentinelLoader()
    
    # 1. DISCOVERY / PREP
    if args.mode in ['prep', 'full']:
        print("Discovering Tiles...")
        years = cfg.params['years_train'] + cfg.params['years_test']
        tile_map = discover_tiles(sl, years)
        print(f"Found {len(tile_map)} unique tile/year combinations.")
        
        print("Creating Patch Index...")
        configs = load_data_and_masks(tile_map)
        create_patch_index(configs, cfg.paths['processed'] + '/patches.csv')

    # 2. TRAINING
    if args.mode in ['train', 'full']:
        print("Loading Training Data...")
        csv_path = cfg.paths['processed'] + '/patches.csv'
        if not os.path.exists(csv_path):
             print("Patches CSV not found. Run with --mode prep first.")
             return
             
        X_train, y_train = load_balanced_dataset(os.path.join(cfg.paths['processed'], 'patches.csv'), sl)
        
        if len(X_train) == 0:
            print("No training data loaded!")
            return

        print(f"Total Samples: {X_train.shape}")
        
        # Multi-Model Training
        train_and_evaluate(X_train, y_train)

if __name__ == "__main__":
    main()
