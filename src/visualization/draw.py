import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

CLASS_NAME_MAP = {
    'crack': '裂缝',
    'pothole': '坑洞',
}

COLOR_MAP = {
    'crack':       (255, 0, 0),
    'pothole':     (0, 255, 0),
}

SEVERITY_MAP = {
    'crack': lambda area, conf: 'severe' if conf > 0.9 else 'medium' if conf > 0.7 else 'light',
    'pothole': lambda area, conf: 'severe' if area > 5000 else 'medium' if area > 1000 else 'light',
}

SEVERITY_NAME_MAP = {
    'severe': '严重',
    'medium': '中等',
    'light': '轻微'
}

FONT = None

def load_font():
    global FONT
    if FONT is not None:
        return FONT
    
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/System/Library/Fonts/PingFang.ttc"
    ]
    
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                FONT = ImageFont.truetype(fp, 20)
                return FONT
            except:
                pass
    
    FONT = ImageFont.load_default()
    return FONT

def get_class_cn_name(class_name):
    return CLASS_NAME_MAP.get(class_name, class_name)

def get_severity_cn_name(severity):
    return SEVERITY_NAME_MAP.get(severity, severity)

def visualize_detection(image, detections, alpha=0.4):
    overlay = image.copy()
    load_font()
    
    defects_list = []
    for det in detections:
        cls = det['class']
        cls_cn = det.get('class_cn', get_class_cn_name(cls))
        mask = det.get('mask')
        bbox = det['bbox']
        conf = det['confidence']
        color = det.get('color', COLOR_MAP.get(cls, (255, 255, 0)))
        
        defects_list.append({
            'bbox': bbox,
            'conf': conf,
            'class_name': cls,
            'class_cn': cls_cn,
            'color': color
        })
        
        if mask is not None:
            mask_8u = (mask * 255).astype(np.uint8)
            if len(mask_8u.shape) == 2:
                mask_8u = cv2.merge([mask_8u] * 3)
            colored_mask = np.zeros_like(image)
            colored_mask[mask_8u[:, :, 0] > 128] = color
            overlay = cv2.addWeighted(overlay, 1 - alpha, colored_mask, alpha, 0)
        
        if bbox is not None:
            cv2.rectangle(overlay, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
    
    if FONT:
        try:
            img_pil = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            
            for defect in defects_list:
                x1, y1, x2, y2 = defect['bbox']
                conf = defect['confidence'] if 'confidence' in defect else defect['conf']
                cls_cn = defect['class_cn']
                color = defect['color']
                
                label = f"{cls_cn} {conf:.2f}"
                
                bbox = draw.textbbox((0, 0), label, font=FONT)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
                
                draw.rectangle([x1, y1 - text_h - 4, x1 + text_w, y1], fill=(0, 0, 0))
                draw.text((x1, y1 - text_h - 2), label, font=FONT, fill=color)
            
            overlay = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except:
            for defect in defects_list:
                x1, y1, x2, y2 = defect['bbox']
                conf = defect['confidence'] if 'confidence' in defect else defect['conf']
                cls_cn = defect['class_cn']
                color = defect['color']
                
                label = f"{cls_cn} {conf:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                label_y = max(y1, label_size[1] + 10)
                cv2.rectangle(overlay, (x1, label_y - label_size[1] - 5),
                              (x1 + label_size[0], label_y), color, -1)
                cv2.putText(overlay, label, (x1, label_y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return overlay

def generate_statistics(detections):
    stats = {
        'total_defects': len(detections),
        'by_class': {},
        'by_class_cn': {},
        'severity_counts': {'severe': 0, 'medium': 0, 'light': 0},
        'severity_counts_cn': {'严重': 0, '中等': 0, '轻微': 0}
    }
    
    for det in detections:
        cls = det['class']
        cls_cn = det.get('class_cn', get_class_cn_name(cls))
        conf = det['confidence']
        bbox = det.get('bbox')
        
        if cls not in stats['by_class']:
            stats['by_class'][cls] = {'count': 0, 'total_area': 0, 'max_area': 0}
            stats['by_class_cn'][cls_cn] = {'count': 0, 'total_area': 0, 'max_area': 0}
        
        stats['by_class'][cls]['count'] += 1
        stats['by_class_cn'][cls_cn]['count'] += 1
        
        if bbox is not None:
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            stats['by_class'][cls]['total_area'] += area
            stats['by_class_cn'][cls_cn]['total_area'] += area
            stats['by_class'][cls]['max_area'] = max(stats['by_class'][cls]['max_area'], area)
            stats['by_class_cn'][cls_cn]['max_area'] = max(stats['by_class_cn'][cls_cn]['max_area'], area)
            
            severity_func = SEVERITY_MAP.get(cls, lambda a, c: 'medium')
            severity = severity_func(area, conf)
            stats['severity_counts'][severity] += 1
            stats['severity_counts_cn'][get_severity_cn_name(severity)] += 1
    
    return stats

def draw_statistics_panel(image, stats):
    panel_width = 250
    panel_height = min(400, image.shape[0])
    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    
    y = 20
    cv2.putText(panel, "检测统计", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    y += 30
    
    cv2.putText(panel, f"总缺陷数: {stats['total_defects']}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    y += 25
    
    for cls, cls_stats in stats['by_class_cn'].items():
        color = COLOR_MAP.get(list(stats['by_class'].keys())[list(stats['by_class_cn'].keys()).index(cls)], (255, 255, 255))
        cv2.putText(panel, f"{cls}: {cls_stats['count']}个", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        y += 20
    
    y += 10
    cv2.putText(panel, "严重程度分布", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    y += 20
    
    severity_colors = {'严重': (255, 50, 50), '中等': (255, 200, 50), '轻微': (50, 255, 50)}
    for severity, count in stats['severity_counts_cn'].items():
        cv2.putText(panel, f"{severity}: {count}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, severity_colors.get(severity, (200, 200, 200)), 1)
        y += 20
    
    result = np.hstack((image, panel))
    return result

def generate_report(image_path, detections):
    import json
    from datetime import datetime
    
    stats = generate_statistics(detections)
    
    report_defects = []
    for det in detections:
        cls_cn = det.get('class_cn', get_class_cn_name(det['class']))
        bbox = det.get('bbox')
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) if bbox else 0
        
        severity_func = SEVERITY_MAP.get(det['class'], lambda a, c: 'medium')
        severity = severity_func(area, det['confidence'])
        severity_cn = get_severity_cn_name(severity)
        
        report_defects.append({
            'class': det['class'],
            'class_cn': cls_cn,
            'confidence': det['confidence'],
            'severity': severity_cn,
            'bbox': bbox
        })
    
    report = {
        'image': image_path,
        'timestamp': datetime.now().isoformat(),
        'total_defects': stats['total_defects'],
        'by_class': stats['by_class_cn'],
        'severity_counts': stats['severity_counts_cn'],
        'defects': report_defects
    }
    
    return json.dumps(report, indent=2, ensure_ascii=False)

load_font()
