from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import yaml

class RoadDamageDetector:
    def __init__(self, model_path=None, model_type='yolov8s'):
        model_path = Path(model_path) if model_path else None
        if model_path and model_path.exists():
            self.model = YOLO(str(model_path))
        else:
            self.model = YOLO(f'{model_type}.pt')
        
        self.class_names = {0: 'crack', 1: 'pothole'}
        
        self.names_cn = {
            'crack': '裂缝',
            'pothole': '坑洞'
        }
        
        self.colors_map = {
            'crack': (255, 0, 0),
            'pothole': (0, 255, 0)
        }
        
        self.load_config()
    
    def load_config(self):
        config_path = Path(__file__).parent.parent.parent / 'configs' / 'data.yaml'
        if config_path.exists():
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                    if 'names_cn' in config:
                        self.names_cn.update(config['names_cn'])
                    if 'colors' in config:
                        for k, v in config['colors'].items():
                            self.colors_map[k] = tuple(v)
            except:
                pass
    
    def get_cn_name(self, class_name):
        return self.names_cn.get(class_name, class_name)
    
    def get_color(self, class_name):
        return self.colors_map.get(class_name, (255, 255, 0))
    
    def train(self, data_yaml, epochs=100, batch_size=8, imgsz=640, **kwargs):
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            **kwargs
        )
        return results
    
    def validate(self, data_yaml=None):
        results = self.model.val(data=data_yaml)
        return results
    
    def predict(self, img, conf=0.5, iou=0.45):
        if isinstance(img, str):
            img = cv2.imread(img)
        
        results = self.model(img, conf=conf, iou=iou)
        
        detections = []
        for result in results:
            boxes = result.boxes
            masks = result.masks
            
            if boxes is not None:
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    bbox = box.xyxy[0].cpu().numpy().astype(int)
                    
                    mask = None
                    if masks is not None:
                        mask = masks[i].cpu().numpy()
                    
                    class_name = self.class_names.get(cls, f'class_{cls}')
                    
                    detections.append({
                        'class': class_name,
                        'class_cn': self.get_cn_name(class_name),
                        'class_id': cls,
                        'confidence': conf,
                        'bbox': bbox.tolist(),
                        'mask': mask,
                        'color': self.get_color(class_name)
                    })
        
        return detections
    
    def export(self, format='onnx', **kwargs):
        return self.model.export(format=format, **kwargs)
    
    def save(self, path):
        self.model.save(str(path))
