import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

from src.config import cfg
from src.data_loader import SentinelLoader, GroundTruthLoader
from src.model import CropClassifier

# Suppress GDAL
os.environ['CPL_LOG'] = 'NUL'
os.environ['CPL_LOG_ERRORS'] = '0'

def load_patch_data(row, sentinel_loader, gt_loader):
    """
    Loads full 128x128 cubes for a single patch row from DF.
    Returns: (X_full, y_full, rgb_preview)
    X_full: (16384, 18)
    y_full: (16384,)
    rgb_preview: (128, 128, 3) Normalized RGB from Peak season
    """
    tid = row['tile_id']
    year = row['year']
    c, r = row['col_off'], row['row_off']
    w, h = 128, 128
    window = Window(c, r, w, h)
    
    # 1. Load Sentinel Stack
    # Note: This opens files every time. Inefficient for bulk, but fine for small viz.
    stack_imgs = sentinel_loader.load_stack(tid, year)
    if any(d is None for d in stack_imgs): return None, None, None
    
    ref = stack_imgs[0]
    
    # 2. Read Bands
    pixel_stack = []
    rgb_vis = None
    
    try:
        # stack_imgs = [Early, Peak, Harvest]
        for i, src in enumerate(stack_imgs):
            b = src.read(window=window)
            if b.shape[1] != h or b.shape[2] != w: return None, None, None
            pixel_stack.append(b)
            
            # Extract Peak RGB (Index 1) for Viz
            # Sentinel bands: 0:Blue, 1:Green, 2:Red, 3:NIR, 4:SWIR1, 5:SWIR2
            if i == 1: # Peak
                # RGB = Red(2), Green(1), Blue(0)
                # Normalize 0-3000 -> 0-1
                red = b[2].astype(float)
                grn = b[1].astype(float)
                blu = b[0].astype(float)
                rgb = np.dstack((red, grn, blu))
                rgb = np.clip(rgb / 3000.0, 0, 1)
                rgb_vis = rgb
                
    except Exception as e:
        print(f"Read error: {e}")
        return None, None, None
    finally:
        for s in stack_imgs: s.close()
        
    full_stack = np.concatenate(pixel_stack, axis=0) # (18, 128, 128)
    
    # 3. Load Masks (Reproject on fly for this window? No, use full tile logic or localized warp)
    # Since we are visualizing, we want accuracy. Best to reuse robust load_warped_mask from main.py
    # But that loaded full tile. For single patch, allocating 25MB is fine.
    
    mask_sug = None
    mask_rice = None
    
    def get_mask_slice(path, refr):
        if not path: return None
        with rasterio.open(path) as src:
            # We must warp to full tile then slice, OR warp to window.
            # Warping to window is tricky with reproject unless we define dst_transform carefully.
            # Easiest: Load full tile mask (it's fast enough 0.5s) then slice.
            full_mask = np.zeros((refr.height, refr.width), dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=full_mask,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=refr.transform,
                dst_crs=refr.crs,
                resampling=Resampling.nearest
            )
            if r+h <= refr.height and c+w <= refr.width:
                return full_mask[r:r+h, c:c+w]
            return None

    # Sugarcane
    mask_sug = get_mask_slice(gt_loader.sugarcane_path, ref)
    
    # Rice
    rice_paths = gt_loader.get_rice_paths(year)
    mask_rice = None
    if rice_paths:
        full_rice = np.zeros((ref.height, ref.width), dtype=np.uint8)
        # We need to union all rice files?
        # Ideally yes.
        # Shortcuts for viz: just take first found? No.
        # Let's do robust.
        
        # Optimization: Just load full rice masks combined
        combined_rice = np.zeros((ref.height, ref.width), dtype=np.uint8)
        for rp in rice_paths:
             m = get_mask_slice(rp, ref) # Wait this calls get_mask_slice which slices.
             # We want full.
             pass
        # Actually reusing existing function logic slightly modified:
        
        for rp in rice_paths:
             with rasterio.open(rp) as src:
                 dest = np.zeros((ref.height, ref.width), dtype=np.uint8)
                 reproject(
                    source=rasterio.band(src, 1),
                    destination=dest,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref.transform,
                    dst_crs=ref.crs,
                    resampling=Resampling.nearest
                 )
                 combined_rice = np.maximum(combined_rice, dest)
        
        if r+h <= ref.height and c+w <= ref.width:
            mask_rice = combined_rice[r:r+h, c:c+w]

    # Combine Labels
    # 0: BG, 1: Sugarcane, 2: Rice
    y_patch = np.zeros((h, w), dtype=np.uint8)
    if mask_sug is not None:
        y_patch[mask_sug == 1] = 1
    if mask_rice is not None:
        y_patch[mask_rice == 1] = 2
        
    X_flat = full_stack.reshape(full_stack.shape[0], -1).T
    y_flat = y_patch.reshape(-1)
    
    return X_flat, y_flat, rgb_vis

def evaluate():
    print("Initializing Evaluation...")
    
    # 1. Load Model
    model_path = os.path.join(cfg.paths['processed'], 'model.joblib')
    if not os.path.exists(model_path):
        print("Model not found!")
        return
    
    # Initialize wrapper manually to load underlying booster if needed, 
    # but joblib load usually returns the object.
    # Our CropClassifier has a 'model' attribute being the XGB.
    # joblib.load might return the CropClassifier instance or the inner model?
    # model code: model.save uses joblib.dump(self.model, ...) -> saves XGBClassifier
    # So we load XGBClassifier directly.
    clf = joblib.load(model_path)
    print("Model loaded.")
    
    # 2. Load Data (2022)
    csv_path = cfg.paths['processed'] + '/patches.csv'
    df = pd.read_csv(csv_path)
    test_df = df[df['year'].isin(cfg.params['years_test'])] # 2022
    print(f"Found {len(test_df)} patches in Test Set (2022).")
    
    if len(test_df) == 0:
        print("No test data found.")
        return

    sl = SentinelLoader()
    gtl = GroundTruthLoader()
    
    # --- METRICS ---
    print("\n--- Computing Metrics (Subsampled) ---")
    # Take random 500 patches for metrics
    subset = test_df.sample(n=min(500, len(test_df)), random_state=99)
    
    y_true_all = []
    y_pred_all = []
    
    # --- METRICS ---
    print("\n--- Computing Metrics (Subsampled) ---")
    # Take random 500 patches for metrics
    subset = test_df.sample(n=min(500, len(test_df)), random_state=99)
    
    y_true_all = []
    y_pred_all = []
    
    # Optimize IO: Group by Tile/Year
    for (tid, year), group in tqdm(subset.groupby(['tile_id', 'year']), desc="Eval Tiles"):
        # Load Stack Once
        stack_imgs = sl.load_stack(tid, year)
        if any(d is None for d in stack_imgs): continue
        
        # Pre-load masks once per tile
        ref = stack_imgs[0]
        
        # Helper for mask loading inside this scope
        def get_mask_slice(path, refr, c, r, w, h):
            # This loads full file every time? No, we should load full file once per tile.
            # But the helper in previous code was inefficient too.
            # Let's verify if we can load full mask once.
            pass
            
        # Re-implementing optimized mask loading from main.py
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
        
        mask_sug = load_warped_mask(gtl.sugarcane_path, ref)
        
        mask_rice = None
        rice_paths = gtl.get_rice_paths(year)
        if rice_paths:
             mask_rice = np.zeros((ref.height, ref.width), dtype=np.uint8)
             for rp in rice_paths:
                 rm = load_warped_mask(rp, ref)
                 if rm is not None:
                     mask_rice = np.maximum(mask_rice, rm)

        try:
            for _, row in group.iterrows():
                c, r = row['col_off'], row['row_off']
                w, h = 128, 128
                window = Window(c, r, w, h)
                
                # Read Sentinel
                pixel_stack = []
                valid = True
                for src in stack_imgs:
                    b = src.read(window=window)
                    if b.shape[1] != h or b.shape[2] != w: valid=False; break
                    pixel_stack.append(b)
                if not valid: continue
                
                full_stack = np.concatenate(pixel_stack, axis=0) # (18, 128, 128)
                
                # Labels
                patch_y = np.zeros((h, w), dtype=np.uint8)
                if mask_sug is not None:
                    if r+h <= ref.height and c+w <= ref.width:
                        patch_y[mask_sug[r:r+h, c:c+w] == 1] = 1
                if mask_rice is not None:
                    if r+h <= ref.height and c+w <= ref.width:
                        patch_y[mask_rice[r:r+h, c:c+w] == 1] = 2
                        
                # Flatten & Stride
                X_flat = full_stack.reshape(full_stack.shape[0], -1).T
                y_flat = patch_y.reshape(-1)
                
                # Stride 10 for speed
                X_sub = X_flat[::10]
                y_sub = y_flat[::10]
                
                # Predict
                pred = clf.predict(X_sub)
                
                y_true_all.append(y_sub)
                y_pred_all.append(pred)

        finally:
            for s in stack_imgs: s.close()
            
    if not y_true_all:
        print("No valid evaluation data found.")
        return

    y_true_flat = np.concatenate(y_true_all)
    y_pred_flat = np.concatenate(y_pred_all)
    
    print("\nClassification Report:")
    # Fix: Specify labels explicitly to handle missing classes in subset
    print(classification_report(y_true_flat, y_pred_flat, labels=[0, 1, 2], target_names=['Background', 'Sugarcane', 'Rice']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true_flat, y_pred_flat, labels=[0, 1, 2]))
    
    # --- VISUALIZATION ---
    print("\n--- Generating Visualizations ---")
    out_dir = cfg.paths['outputs']
    os.makedirs(out_dir, exist_ok=True)
    
    # Pick specific samples: some with crops
    viz_subset = test_df[(test_df['n_sugarcane'] > 500) | (test_df['n_rice'] > 500)].sample(n=5, random_state=123)
    
    if len(viz_subset) < 5:
        viz_subset = test_df.sample(n=5, random_state=123)
        
    for i, (_, row) in enumerate(viz_subset.iterrows()):
        X, y, rgb = load_patch_data(row, sl, gtl)
        if X is None: continue
        
        # Predict Full Image
        pred = clf.predict(X)
        pred_img = pred.reshape(128, 128)
        gt_img = y.reshape(128, 128)
        
        # Plot
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Sentinel FCC
        axes[0].imshow(rgb)
        axes[0].set_title("Sentinel-2 (Peak RGB)")
        axes[0].axis('off')
        
        # GT
        # Color map: 0:Black, 1:Green(Sug), 2:Yellow(Rice)
        cmap = plt.cm.colors.ListedColormap(['black', 'green', 'yellow'])
        bounds = [0, 1, 2, 3]
        norm = plt.cm.colors.BoundaryNorm(bounds, cmap.N)
        
        axes[1].imshow(gt_img, cmap=cmap, norm=norm, interpolation='nearest')
        axes[1].set_title(f"Ground Truth\n(S={row['n_sugarcane']}, R={row['n_rice']})")
        axes[1].axis('off')
        
        # Pred
        axes[2].imshow(pred_img, cmap=cmap, norm=norm, interpolation='nearest')
        axes[2].set_title("Prediction")
        axes[2].axis('off')
        
        # Overlay/Difference (Optional)
        # Correct=Green, Error=Red
        diff = np.zeros((128, 128, 3))
        diff[pred_img == gt_img] = [0, 1, 0] # Match
        diff[pred_img != gt_img] = [1, 0, 0] # Mismatch
        axes[3].imshow(diff)
        axes[3].set_title("Error Map (Green=Correct)")
        axes[3].axis('off')
        
        fname = os.path.join(out_dir, f"eval_sample_{i}_{row['tile_id']}_{row['year']}.png")
        plt.savefig(fname, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved visualization: {fname}")

if __name__ == "__main__":
    evaluate()
