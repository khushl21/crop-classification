import rasterio
import os
import glob
import numpy as np
from rasterio.warp import transform_bounds
from src.config import cfg

def check():
    # 1. Get a sentinel file
    sentinel_dir = cfg.paths['sentinel_raw']
    tifs = list(glob.glob(f"{sentinel_dir}/**/*.tif", recursive=True))
    if not tifs:
        print("No Sentinel TIFs found?")
        return
    
    s_path = tifs[0]
    
    # 2. Get GT file
    gt_path = cfg.paths['ground_truth']['sugarcane']
    
    print(f"Checking Sentinel: {s_path}")
    with rasterio.open(s_path) as src:
        print(f"Sentinel CRS: {src.crs}")
        print(f"Sentinel Bounds: {src.bounds}")
        
        # Transform bounds to EPSG:4326
        left, bottom, right, top = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
        print(f"Sentinel Bounds (Lat/Lon): {left}, {bottom}, {right}, {top}")
        
        # Check data stats
        d = src.read(1)
        print(f"Sentinel Band 1 Stats: Min={d.min()}, Max={d.max()}, Mean={d.mean()}")
        print(f"Sentinel Zeros count: {np.sum(d == 0)} / {d.size} ({np.sum(d == 0)/d.size:.2%})")

    print(f"Checking GT: {gt_path}")
    if not os.path.exists(gt_path):
        print("GT Path not found!")
        return
        
    with rasterio.open(gt_path) as src:
        print(f"GT CRS: {src.crs}")
        print(f"GT Bounds: {src.bounds}")
        
        gt_left, gt_bottom, gt_right, gt_top = src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top
        
        # Simple Overlap Check
        x_overlap = max(0, min(right, gt_right) - max(left, gt_left))
        y_overlap = max(0, min(top, gt_top) - max(bottom, gt_bottom))
        
        if x_overlap > 0 and y_overlap > 0:
            print("Conclusion: FILES OVERLAP.")
            
            # Check unique values in GT
            # Read a small window or subsample if large
            print(f"GT Nodata Value: {src.nodata}")
            
            # Test direct Reproject
            print("Testing rasterio.warp.reproject...")
            from rasterio.warp import reproject, Resampling
            
            with rasterio.open(s_path) as ref:
                dest = np.zeros((ref.height, ref.width), dtype=np.uint8)
                
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dest,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref.transform,
                    dst_crs=ref.crs,
                    resampling=Resampling.nearest,
                    src_nodata=0, # Assuming 0 is background? Or None?
                    dst_nodata=0
                )
                
                print(f"Reproject Unique Values: {np.unique(dest)}")
                print(f"Reproject Sum: {np.sum(dest)}")
                
            print("Testing WarpedVRT Read (Full Scan)...")
            from rasterio.vrt import WarpedVRT
            # ... existing VRT code ...
            from rasterio.vrt import WarpedVRT
            from rasterio.enums import Resampling
            
            with rasterio.open(s_path) as ref:
                 print(f"Ref Size: {ref.width}x{ref.height}")
                 # Use a scale factor to speed up if needed, or read full if memory allows (~30MB for 10km tile is fine)
                 # Sentinel tile is ~5000x5000 -> 25MB uint8. Safe to read full.
                 
                 with WarpedVRT(src, csr=ref.crs, transform=ref.transform, width=ref.width, height=ref.height, 
                                resampling=Resampling.nearest, nodata=0, dtype='uint8') as vrt:
                      
                      # Read full
                      v_data = vrt.read(1)
                      print(f"VRT Full Unique Values: {np.unique(v_data)}")
                      print(f"VRT Full Sum: {np.sum(v_data)}")
                      
                      if np.sum(v_data) == 0:
                          print("CRITICAL: WarpedVRT is empty!")
                      else:
                          print("Success: WarpedVRT has data.")
                      
        else:
            print("Conclusion: NO OVERLAP.")

if __name__ == "__main__":
    check()
