import numpy as np

def calculate_iou(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1
    x1g, y1g, x2g, y2g = bbox2
    
    xi1 = max(x1, x1g)
    yi1 = max(y1, y1g)
    xi2 = min(x2, x2g)
    yi2 = min(y2, y2g)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    bbox1_area = (x2 - x1) * (y2 - y1)
    bbox2_area = (x2g - x1g) * (y2g - y1g)
    
    union_area = bbox1_area + bbox2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def calculate_precision_recall(preds, gts, iou_threshold=0.5):
    tp = 0
    fp = 0
    fn = len(gts)
    
    matched_gts = set()
    
    for pred in preds:
        max_iou = 0
        max_gt_idx = -1
        
        for i, gt in enumerate(gts):
            if i in matched_gts:
                continue
            
            iou = calculate_iou(pred['bbox'], gt['bbox'])
            if iou > max_iou:
                max_iou = iou
                max_gt_idx = i
        
        if max_iou >= iou_threshold:
            tp += 1
            matched_gts.add(max_gt_idx)
            fn -= 1
        else:
            fp += 1
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    return precision, recall

def calculate_f1(precision, recall):
    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)

def calculate_map(preds_list, gts_list, iou_thresholds=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]):
    aps = []
    
    for iou_threshold in iou_thresholds:
        precisions = []
        recalls = []
        
        for preds, gts in zip(preds_list, gts_list):
            p, r = calculate_precision_recall(preds, gts, iou_threshold)
            precisions.append(p)
            recalls.append(r)
        
        avg_p = np.mean(precisions) if precisions else 0
        aps.append(avg_p)
    
    map_all = np.mean(aps)
    
    return {
        'mAP@0.5': aps[0],
        'mAP@0.5:0.95': map_all,
        'precisions': precisions,
        'recalls': recalls
    }
