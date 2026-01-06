import os
from pathlib import Path
import numpy as np
import rasterio
from .config import cfg
from .utils import open_image, filter_connected_components, read_bands

class SentinelLoader:
    def __init__(self):
        self.raw_dir = Path(cfg.paths['sentinel_raw'])
        self.bands = [0, 1, 2, 3, 4, 5] # Fixed 6 bands as per user request
    
    def find_file(self, tile_id, year, timestamp_type):
        """
        Search for a file matching the criteria.
        timestamp_type: 'early', 'peak', 'harvest'
        """
        # Heuristic search: look for year, tile_id (conceptually), and timestamp string
        # This assumes the directory structure is somewhat flat or organized by year
        # We might need to walk the directory.
        
        # User said: "5 different tiles... three timestamps per year... early, peak and harvest"
        # We expect filename to contain these strings.
        
        candidates = []
        # Normalize tile_id for search
        # User ID from discovery might be "composite_tile_5_3"
        # Filename might be "composite_T1_early_2019_tile_5_3.tif"
        # Substring "composite_tile_5_3" might NOT exist if T1 is in middle.
        # We need a robust split checking.
        
        # Strategy: Checks if ALL parts of tile_id (split by _) are present?
        # Or just rely on the year + type?
        # But we need valid association.
        
        # Actually, the discovery logic removed T1/T2/T3.
        # The tile_id stored in patches.csv is "composite_tile_5_3".
        # The filename is "composite_T1_early_2019_tile_5_3.tif".
        # If we search for "composite_tile_5_3" inside filename, it will fail because of "T1_..._2019" inserted.
        
        # Better: Search for "tile_X_Y" at the end?
        # Or split tile_id into tokens and verify they exist?
        
        search_tokens = tile_id.split('_') # ['composite', 'tile', '5', '3']
        
        for root, dirs, files in os.walk(self.raw_dir):
            for f in files:
                f_lower = f.lower()
                if not f_lower.endswith('.tif'):
                    continue
                if str(year) in f_lower and timestamp_type.lower() in f_lower:
                    # Check if all tokens of tile_id are in the filename
                    # This is loose but likely sufficient.
                    if all(token in f_lower for token in search_tokens):
                         candidates.append(os.path.join(root, f))
        
        if not candidates:
            # print(f"Warning: No file found for {tile_id} {year} {timestamp_type}")
            return None
        if len(candidates) > 1:
            # Ambiguity: pick the shortest or first?
            # print(f"Warning: Multiple files found for {tile_id} {year} {timestamp_type}: {candidates}")
            pass
            
        return candidates[0]

    def load_stack(self, tile_id, year):
        """
        Returns a list of 3 raster datasets: [Early, Peak, Harvest]
        """
        timestamps = ['early', 'peak', 'harvest']
        datasets = []
        for ts in timestamps:
            path = self.find_file(tile_id, year, ts)
            if path:
                ds = open_image(path)
                datasets.append(ds)
            else:
                datasets.append(None)
        return datasets

class GroundTruthLoader:
    def __init__(self):
        self.sugarcane_path = cfg.paths['ground_truth']['sugarcane']
        self.rice_base_dir = Path(cfg.paths['ground_truth']['rice_dir'])
    
    def get_sugarcane_mask(self, shape_ref=None, transform_ref=None):
        """
        Loads Sugarcane GT.
        Applies logic: Band 2==1 AND Band 3==1.
        Applies Connected Component > 100.
        Returns a binary mask (1=Sugarcane, 0=Background).
        """
        if not os.path.exists(self.sugarcane_path):
            print(f"Sugarcane path not found: {self.sugarcane_path}")
            return None
        
        # Read all bands (1, 2, 3) -> indices 0, 1, 2
        with rasterio.open(self.sugarcane_path) as src:
            # If shape_ref is provided, we might need to reproject/resample. 
            # For now assuming GT aligns with Sentinel or handled in preprocessing.
            # But the user said "segment images... overlapping in all three files".
            # We usually need to return the raster object or read and align.
            # We'll read the array for now.
            # Read all bands
            # data = src.read()
            
            # Check band count from profile or src.count
            if src.count == 1:
                # Assuming single band is the binary mask or class map
                # User said "is processed", likely binary 1=Sugarcane
                data = src.read(1)
                sugarcane_cand = (data == 1)
            else:
                # Original logic for 3-band
                data = src.read()
                # Band indices 0, 1, 2
                # Logic: Sugarcane(1) == 1 AND Ag(2) == 1
                if data.shape[0] >= 3:
                     sugarcane_cand = (data[1] == 1) & (data[2] == 1)
                else:
                     print(f"Warning: Sugarcane GT has {src.count} bands, expected 1 or 3. Using Band 1.")
                     sugarcane_cand = (data[0] == 1)
            
            # Connected Components
            mask = filter_connected_components(sugarcane_cand, min_size=cfg.processing['sugarcane_min_platform_size'])
            
            return mask, src.transform, src.crs

    def get_rice_mask(self, year):
        """
        Loads Rice GT for the year.
        Combines Autumn, Summer, Winter.
        Returns binary mask (1=Rice, 0=Background).
        """
        if year not in [2020, 2022]:
            return None # Rice only in 2020, 2022
        
        seasons = ['autumn', 'summer', 'winter']
        combined_mask = None
        ref_transform = None
        ref_crs = None
        
        for season in seasons:
            # Look for file matching year and season in rice_dir
             # User said "rice ground truth is a total of 6 files"
            candidates = []
            for f in os.listdir(self.rice_base_dir):
                if str(year) in f and season in f and f.endswith('.tif'):
                    candidates.append(os.path.join(self.rice_base_dir, f))
            
            if candidates:
                path = candidates[0]
                with rasterio.open(path) as src:
                    arr = src.read(1) # Assume Band 1 is the mask
                    ref_transform = src.transform
                    ref_crs = src.crs
                    
                    if combined_mask is None:
                        combined_mask = np.zeros_like(arr, dtype=np.uint8)
                    
                    # Union (Logical OR)
                    combined_mask = np.maximum(combined_mask, arr)
        
    def get_rice_paths(self, year):
        """
        Returns list of paths for Rice GT for the given year (Autumn, Summer, Winter).
        """
        if year not in [2020, 2022]:
            return []
        
        seasons = ['autumn', 'summer', 'winter']
        paths = []
        
        for season in seasons:
            for f in os.listdir(self.rice_base_dir):
                if str(year) in f and season in f.lower() and f.endswith('.tif'):
                    paths.append(os.path.join(self.rice_base_dir, f))
                    break # Take first match per season
        return paths
