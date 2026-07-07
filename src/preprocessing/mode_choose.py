import cv2
import numpy as np

current_mode = 'auto'  # 'off', 'on', 'auto' - 关闭增强、持续增强、自动感知


def set_enhance_mode(mode):
    """设置增强模式"""
    global current_mode
    if mode in ['off', 'on', 'auto']:
        current_mode = mode
    else:
        print(f"[mode_choose.py] 无效模式: {mode}")


def get_enhance_mode():
    """获取当前增强模式"""
    return current_mode


def analyze_image_quality(img):
    """分析图像质量"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    
    return {
        'mean': mean_brightness,
        'is_dark': mean_brightness < 60,
        'is_overexposed': mean_brightness > 200
    }


def should_enhance(img):
    """判断是否需要增强及增强模式"""
    mode = get_enhance_mode()
    
    if mode == 'off':
        # 关闭增强模式
        return (False, "关闭增强", 'off')
    
    if mode == 'on':
        # 持续增强模式，统一使用lol_v1
        return (True, "持续增强", 'lol_v1')
    
    # 自动感知模式：分析图像质量，需要增强时使用lol_v1
    quality = analyze_image_quality(img)
    
    if quality['is_dark']:
        return (True, f"自动增强(亮度不足:{quality['mean']:.1f})", 'lol_v1')
    
    if quality['is_overexposed']:
        return (True, f"自动增强(曝光过度:{quality['mean']:.1f})", 'lol_v1')
    
    return (False, "光照正常", 'auto')