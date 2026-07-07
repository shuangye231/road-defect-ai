import cv2
import numpy as np
from .denoise import denoise_image
from .enhance import enhance_image
from .augment import augment_image

class PreprocessingPipeline:
    def __init__(self, config=None):
        self.config = config or {
            'denoise_method': 'bilateral',
            'enhance_method': 'clahe',
            'input_size': (640, 640),
            'normalize': True
        }
    
    def process(self, img, mode='train'):
        img = denoise_image(img, method=self.config['denoise_method'])
        
        img = enhance_image(img, method=self.config['enhance_method'])
        
        if mode == 'train':
            img = augment_image(img)
        
        img = cv2.resize(img, self.config['input_size'], interpolation=cv2.INTER_LINEAR)
        
        if self.config['normalize']:
            img = img.astype(np.float32) / 255.0
        
        return img
    
    def __call__(self, img, mode='train'):
        return self.process(img, mode)
