# -*- coding: utf-8 -*-
"""Read a north-up GeoTIFF and convert degrees to kilometres (WGS 84)."""
import math
import numpy as np


def km_per_deg(lat):
    """kilometres per degree of latitude and of longitude at a latitude (WGS 84, series expansion)"""
    phi = math.radians(lat)
    lat_km = 111.13295 - 0.55982 * math.cos(2 * phi) + 0.00117 * math.cos(4 * phi)
    lon_km = 111.41288 * math.cos(phi) - 0.09350 * math.cos(3 * phi) + 0.00012 * math.cos(5 * phi)
    return lat_km, lon_km


def read_tif(path):
    """(array, extent (left, right, bottom, top)) from a north-up GeoTIFF; rasterio when available, Pillow otherwise"""
    try:
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read(1); b = src.bounds
        return arr, (b.left, b.right, b.bottom, b.top)
    except ImportError:
        from PIL import Image
        im = Image.open(path); t = im.tag_v2[34264]; dx, lon0, dy, lat0 = t[0], t[3], t[5], t[7]; arr = np.array(im)
        return arr, (lon0, lon0 + arr.shape[1] * dx, lat0 + arr.shape[0] * dy, lat0)
