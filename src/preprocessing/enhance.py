import cv2
import numpy as np

def clahe_enhance(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    if len(img.shape) == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        enhanced = clahe.apply(img)
    
    return enhanced

def histogram_equalization(img):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    else:
        return cv2.equalizeHist(img)

def gamma_correction(img, gamma=1.0):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

def enhance_image(img, method='clahe', **kwargs):
    methods = {
        'clahe': clahe_enhance,
        'histogram': histogram_equalization,
        'gamma': gamma_correction
    }
    
    if method not in methods:
        raise ValueError(f"Unknown enhance method: {method}. Available: {list(methods.keys())}")
    
    return methods[method](img, **kwargs)
