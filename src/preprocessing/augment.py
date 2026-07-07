import cv2
import numpy as np
import random

def random_brightness(img, delta=-30, delta_range=60):
    brightness = delta + np.random.randint(0, delta_range)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(int) + brightness, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def random_contrast(img, alpha_range=(0.7, 1.3)):
    alpha = random.uniform(*alpha_range)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=0)

def random_sharpness(img, sigma_range=(0.5, 1.5)):
    sigma = random.uniform(*sigma_range)
    kernel = np.array([[0, -1, 0], [-1, 5*sigma, -1], [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def add_gaussian_noise(img, sigma_range=(0, 5)):
    sigma = random.uniform(*sigma_range)
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy

def random_flip(img, p=0.5):
    if random.random() < p:
        return cv2.flip(img, 1)
    return img

def random_rotate(img, angle_range=(-15, 15)):
    angle = random.uniform(*angle_range)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def augment_image(img, augment_list=None):
    if augment_list is None:
        augment_list = ['brightness', 'contrast', 'flip']
    
    augments = {
        'brightness': lambda img: random_brightness(img),
        'contrast': lambda img: random_contrast(img),
        'sharpness': lambda img: random_sharpness(img),
        'noise': lambda img: add_gaussian_noise(img),
        'flip': lambda img: random_flip(img),
        'rotate': lambda img: random_rotate(img)
    }
    
    for aug in augment_list:
        if aug in augments:
            img = augments[aug](img)
    
    return img
