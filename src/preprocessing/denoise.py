import cv2
import numpy as np

def bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

def non_local_means_denoising(img, h=10):
    if len(img.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    else:
        return cv2.fastNlMeansDenoising(img, None, h, 7, 21)

def gaussian_filter(img, ksize=(5, 5), sigmaX=0):
    return cv2.GaussianBlur(img, ksize, sigmaX)

def denoise_image(img, method='bilateral', **kwargs):
    methods = {
        'bilateral': bilateral_filter,
        'nlmeans': non_local_means_denoising,
        'gaussian': gaussian_filter
    }
    
    if method not in methods:
        raise ValueError(f"Unknown denoise method: {method}. Available: {list(methods.keys())}")
    
    return methods[method](img, **kwargs)
