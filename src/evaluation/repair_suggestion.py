import json
import os
import sys


class RepairSuggestionGenerator:
    def __init__(self, use_api=False):
        self.use_api = use_api
        self.repair_rules = {
            'crack': {
                'severe': {
                    'risk': '高',
                    'timing': '3日内',
                    'steps': ['病害区域切割成规则矩形边界', '清除松散料并保证壁垂直', '裂缝处刷沥青后分层摊铺压实', '新旧路面接缝处贴缝处理'],
                    'inspection': '裂缝位置位于路面中部常规行车区域，尺寸较大应重点巡查轮迹带范围，防止扩展引发安全风险'
                },
                'medium': {
                    'risk': '中',
                    'timing': '7日内',
                    'steps': ['清理裂缝内杂物和尘土', '灌入专用裂缝密封胶', '表面抹平压实', '养护4小时后开放交通'],
                    'inspection': '裂缝走向与行车方向平行，需关注车辆碾压后的扩展情况'
                },
                'light': {
                    'risk': '低',
                    'timing': '常规养护',
                    'steps': ['简单清理裂缝表面', '灌入低粘度密封胶', '无需封闭交通'],
                    'inspection': '作为预防性养护项目，定期观测发展趋势'
                }
            },
            'pothole': {
                'severe': {
                    'risk': '紧急',
                    'timing': '立即处理',
                    'steps': ['划定作业区域并警示', '切除坑洞至坚实基层', '清理废料并喷洒粘层油', '分层填补沥青混合料并压实'],
                    'inspection': '坑洞深度超过5cm，严重影响行车舒适性和安全性，需立即修复'
                },
                'medium': {
                    'risk': '高',
                    'timing': '3日内',
                    'steps': ['清理坑洞内松散材料', '喷洒乳化沥青粘层', '填补冷补料至略高于路面', '碾压密实'],
                    'inspection': '坑洞面积较大，雨后易积水，影响行车安全'
                },
                'light': {
                    'risk': '中',
                    'timing': '7日内',
                    'steps': ['清理坑洞', '填补冷补材料', '人工夯实'],
                    'inspection': '小型坑槽，短期内不会对行车造成严重影响'
                }
            }
        }

    def generate(self, detections):
        if not detections:
            return {
                'risk_level': '低风险',
                'disposal_timing': '无需维修处置，纳入常规巡检周期',
                'repair_steps': [
                    '保留本次检测图像和阈值配置，作为后续路况对比基线',
                    '维持现有通行与养护安排，不安排临时封闭或修补作业',
                    '雨后、夜间低照度或重载车辆通行后，可抽样复检一次'
                ],
                'inspection_reminder': '当前样本未识别到裂缝或坑洞，建议继续关注路肩、车道边线、排水区域和轮迹带；如后续出现连续细纹、局部沉陷或积水痕迹，再提高复核优先级'
            }

        worst_severity = 'light'
        worst_class = None

        for det in detections:
            cls = det.get('class', 'crack')
            severity = det.get('severity', 'light')
            severity_order = {'severe': 0, 'medium': 1, 'light': 2}

            if severity_order.get(severity, 2) < severity_order.get(worst_severity, 2):
                worst_severity = severity
                worst_class = cls

        if worst_class is None:
            worst_class = 'crack'

        rules = self.repair_rules.get(worst_class, self.repair_rules['crack'])
        rule = rules.get(worst_severity, rules['light'])

        summary = {
            'risk_level': rule['risk'],
            'disposal_timing': rule['timing'],
            'repair_steps': rule['steps'],
            'inspection_reminder': rule['inspection']
        }

        return summary


def generate_repair_report(detections):
    generator = RepairSuggestionGenerator()
    suggestion = generator.generate(detections)

    report = {
        '缺陷统计': {
            '总数': len(detections),
            '按类别': {},
            '按严重程度': {'严重': 0, '中等': 0, '轻微': 0}
        },
        '风险评估': suggestion['risk_level'],
        '处置时效': suggestion['disposal_timing'],
        '修复方案': suggestion['repair_steps'],
        '巡检建议': suggestion['inspection_reminder']
    }

    for det in detections:
        cls = det.get('class', 'crack')
        severity = det.get('severity', 'light')
        cls_cn = {'crack': '裂缝', 'pothole': '坑洞'}.get(cls, cls)
        severity_cn = {'severe': '严重', 'medium': '中等', 'light': '轻微'}.get(severity, severity)

        if cls_cn not in report['缺陷统计']['按类别']:
            report['缺陷统计']['按类别'][cls_cn] = 0
        report['缺陷统计']['按类别'][cls_cn] += 1
        report['缺陷统计']['按严重程度'][severity_cn] += 1

    return report
