import torch
import cv2
import numpy as np
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))

try:
    from .IAT_main import IAT
except ImportError:
    try:
        sys.path.insert(0, current_dir)
        from IAT_main import IAT
    except ImportError as e:
        print(f"[IAT_enhance.py] 导入失败: {e}")
        IAT = None


class IATEnhancer:
    def __init__(self, model_path, device='cpu'):
        self.device = device
        self.model = None
        self.model_path = model_path
        
        if IAT is None:
            return

        try:
            self.model = IAT(in_dim=3, with_global=True, type='exposure')
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在: {model_path}")
                
            checkpoint = torch.load(model_path, map_location=device)
            
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                elif 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                self.model = checkpoint

            self.model.to(self.device)
            self.model.eval()
            
        except Exception as e:
            print(f"[IAT_enhance.py] 初始化失败: {e}")
            self.model = None

    def enhance(self, frame):
        if self.model is None:
            return frame

        try:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = img_rgb.astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).unsqueeze(0)
            img_tensor = img_tensor.to(self.device)

            with torch.no_grad():
                _, _, enhanced_tensor = self.model(img_tensor)
            
            enhanced_img = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_img = np.clip(enhanced_img * 255, 0, 255).astype(np.uint8)
            
            return cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)

        except Exception as e:
            print(f"[IAT_enhance.py] 增强出错: {e}")
            return frame


_enhancer_instances = {}


def get_iat_enhancer(model_name='exposure', device='cpu'):
    iat_models_dir = os.path.join(root_dir, 'models', 'iat')
    
    if model_name == 'lol':
        path = os.path.join(iat_models_dir, 'best_Epoch_lol_v1.pth')
    else:
        path = os.path.join(iat_models_dir, 'best_Epoch_exposure.pth')
    
    instance_key = f"{path}_{device}"
    
    if instance_key in _enhancer_instances:
        inst = _enhancer_instances[instance_key]
        if inst.model is not None:
            return inst
        else:
            del _enhancer_instances[instance_key]

    if not os.path.exists(path):
        print(f"[IAT_enhance.py] 模型文件未找到: {path}")
        return None

    new_enhancer = IATEnhancer(path, device=device)

    if new_enhancer.model:
        _enhancer_instances[instance_key] = new_enhancer
        
    return new_enhancer
