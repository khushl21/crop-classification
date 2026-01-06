import rasterio
from rasterio.windows import Window
import numpy as np
import cv2
from pathlib import Path

def open_image(path):
    """Opens a raster file and returns the dataset object."""
    try:
        return rasterio.open(path)
    except Exception as e:
        print(f"Error opening {path}: {e}")
        return None

def read_bands(path, bands=None):
    """
    Reads specific bands from a raster.
    bands: list of 0-based indices. if None, reads all.
    Note: Rasterio uses 1-based indexing for read().
    """
    with rasterio.open(path) as src:
        if bands is None:
            data = src.read()
        else:
            # rasterio expects 1-based indexes
            indexes = [b + 1 for b in bands]
            data = src.read(indexes)
        return data, src.profile

def filter_connected_components(mask, min_size=100):
    """
    Keeps only connected components in the binary mask (1s) 
    that are larger than min_size pixels.
    """
    # Ensure uint8 type
    mask = mask.astype(np.uint8)
    # findContours or connectedComponentsWithStats
    nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    # sizes is stats[:, -1]
    # stats[0] is the background, usually we skip it if we only care about foreground
    sizes = stats[:, -1]
    
    new_mask = np.zeros_like(mask)
    
    # component 0 is background
    for i in range(1, nb_components):
        if sizes[i] >= min_size:
            new_mask[output == i] = 1
            
    return new_mask

def get_common_bounds(raster_paths):
    """
    Returns the intersection bounding box of multiple rasters.
    Returns: (left, bottom, right, top) in the CRS of the first raster.
    Assumes all rasters have the same CRS.
    """
    lefts, bottoms, rights, tops = [], [], [], []
    
    for p in raster_paths:
        with rasterio.open(p) as src:
            lefts.append(src.bounds.left)
            bottoms.append(src.bounds.bottom)
            rights.append(src.bounds.right)
            tops.append(src.bounds.top)
            
    # Intersection
    res_left = max(lefts)
    res_bottom = max(bottoms)
    res_right = min(rights)
    res_top = min(tops)
    
    if res_left >= res_right or res_bottom >= res_top:
        raise ValueError("No overlap found between rasters.")
        
    return (res_left, res_bottom, res_right, res_top)

def save_geotiff(path, data, profile):
    """
    Saves a numpy array as a GeoTIFF.
    data: (bands, height, width) array.
    profile: rasterio profile dict.
    """
    # Create directory if needed
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    # Update profile
    profile.update(
        count=data.shape[0],
        dtype=data.dtype
    )
    
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(data)
