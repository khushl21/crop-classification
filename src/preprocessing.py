import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
from pathlib import Path
from .config import cfg

from rasterio.warp import reproject, Resampling

def process_tile_stack(tile_id, year, sentinel_paths, sugarcane_gt_path, rice_gt_paths):
    """
    Process a single tile stack.
    sentinel_paths: [path_early, path_peak, path_harvest]
    sugarcane_gt_path: path to GT file (str). 
    rice_gt_paths: list of paths to GT files (str).
    """
    patch_size = cfg.params['patch_size']
    records = []
    
    # 1. Validation strings
    all_paths = [p for p in sentinel_paths if p is not None]
    if len(all_paths) < 3:
        return []

    # Open all datasets (Sentinel + GT)
    # Debug stats
    stats = {'total': 0, 'skip_nodata': 0, 'skip_ts': 0, 'valid': 0}

    try:
        src_ph = [rasterio.open(p) for p in sentinel_paths]
        ref = src_ph[0]
        height = ref.height
        width = ref.width
        
        # Pre-compute Masks (Full Tile Reprojection)
        mask_sug = None
        mask_rice = None
        
        def load_warped_mask(gt_path):
             if not gt_path: return None
             with rasterio.open(gt_path) as src:
                 dest = np.zeros((height, width), dtype=np.uint8)
                 reproject(
                    source=rasterio.band(src, 1),
                    destination=dest,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref.transform,
                    dst_crs=ref.crs,
                    resampling=Resampling.nearest
                 )
                 return dest

        if sugarcane_gt_path:
             mask_sug = load_warped_mask(sugarcane_gt_path)
             
        if rice_gt_paths:
             # Combine Multiple Seasons (Logical OR)
             mask_rice = np.zeros((height, width), dtype=np.uint8)
             for p in rice_gt_paths:
                 m = load_warped_mask(p)
                 if m is not None:
                     mask_rice = np.maximum(mask_rice, m)

        for row in range(0, height, patch_size):
            for col in range(0, width, patch_size):
                w = min(patch_size, width - col)
                h = min(patch_size, height - row)
                if w < patch_size or h < patch_size: continue 
                
                stats['total'] += 1
                window = Window(col, row, w, h)
                
                try:
                    d1 = ref.read(1, window=window)
                    if np.any(d1 == 0): 
                        stats['skip_nodata'] += 1
                        continue
                    
                    valid_ts = True
                    for s in src_ph[1:]:
                        d_other = s.read(1, window=window)
                        if np.any(d_other == 0):
                            valid_ts = False; break
                    if not valid_ts: 
                        stats['skip_ts'] += 1
                        continue

                    # processing stats ... (same as before)
                    # Compute GT stats from Pre-loaded Masks
                    n_sugarcane = 0
                    n_rice = 0
                    n_bg = 0
                    
                    if mask_sug is not None:
                        # Slice array
                        sub_s = mask_sug[row:row+h, col:col+w]
                        n_sugarcane = np.sum(sub_s == 1)
                        
                    if mask_rice is not None:
                        sub_r = mask_rice[row:row+h, col:col+w]
                        n_rice = np.sum(sub_r == 1)
                    
                    total = w * h
                    n_bg = total - n_sugarcane - n_rice
                    
                    records.append({
                        'tile_id': tile_id, 'year': year, 'col_off': col, 'row_off': row,
                        'n_sugarcane': int(n_sugarcane), 'n_rice': int(n_rice), 'n_bg': int(n_bg)
                    })
                    stats['valid'] += 1

                except Exception as e:
                    print(f"Error processing window: {e}")
                    continue
    finally:
        for s in src_ph: s.close()
        
    print(f"DEBUG Tile {tile_id} {year}: {stats}")
    return records

    return records

    return records

def create_patch_index(tile_configs, output_csv):
    """
    tile_configs: List of dicts with PATHS to masks.
    """
    all_records = []
    
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    
    for tc in tqdm(tile_configs, desc="Indexing Patches"):
        recs = process_tile_stack(
            tc['id'], tc['year'], 
            tc['sentinel'], 
            tc['sugarcane_path'], # Changed key from mask to path
            tc['rice_path']       # Changed key from mask to path
        )
        all_records.extend(recs)
    
    if not all_records:
        print("No valid patches found!")
        return pd.DataFrame()
        
    df = pd.DataFrame(all_records)
    df.to_csv(output_csv, index=False)
    print(f"Saved patch index to {output_csv} with {len(df)} patches.")
    return df
