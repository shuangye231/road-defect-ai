import cv2
import numpy as np
import os
import sys
import time
import subprocess
from pathlib import Path

try:
    import imageio_ffmpeg
    FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG_BIN = 'ffmpeg'
sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from visualization import visualize_detection
except ImportError:
    def visualize_detection(image, detections):
        if detections is None or len(detections) == 0:
            return image
        result = image.copy()
        for det in detections:
            bbox = det.get('bbox')
            if bbox is None:
                continue
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        return result


class DefectTracker:
    def __init__(self, distance_threshold=80, missing_frame_threshold=20):
        self.tracked_defects = {}
        self.next_id = 0
        self.distance_threshold = distance_threshold
        self.missing_frame_threshold = missing_frame_threshold

    def calculate_distance(self, center1, center2):
        return np.sqrt((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2)

    def update(self, detections):
        current_centers = []
        for det in detections:
            bbox = det.get('bbox')
            if bbox is not None:
                center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
                current_centers.append((center, det))

        matched_ids = set()
        new_tracked = {}

        for center, det in current_centers:
            best_id = None
            best_dist = float('inf')

            for t_id, t_info in self.tracked_defects.items():
                if t_id in matched_ids:
                    continue
                dist = self.calculate_distance(center, t_info['center'])
                if dist < best_dist and dist < self.distance_threshold:
                    best_dist = dist
                    best_id = t_id

            if best_id is not None:
                matched_ids.add(best_id)
                new_tracked[best_id] = {
                    'center': center,
                    'detection': det,
                    'missing_frames': 0,
                    'first_seen': self.tracked_defects[best_id]['first_seen'],
                    'last_seen': time.time()
                }
            else:
                new_tracked[self.next_id] = {
                    'center': center,
                    'detection': det,
                    'missing_frames': 0,
                    'first_seen': time.time(),
                    'last_seen': time.time()
                }
                self.next_id += 1

        for t_id in self.tracked_defects:
            if t_id not in matched_ids:
                t_info = self.tracked_defects[t_id]
                t_info['missing_frames'] += 1
                if t_info['missing_frames'] < self.missing_frame_threshold:
                    new_tracked[t_id] = t_info

        self.tracked_defects = new_tracked

        tracked_detections = []
        for t_id, t_info in self.tracked_defects.items():
            det = t_info['detection'].copy()
            det['track_id'] = t_id
            det['track_center'] = t_info['center']
            tracked_detections.append(det)

        return tracked_detections


class VideoProcessor:
    def __init__(self, detector, enhancer=None, tracker=None):
        self.detector = detector
        self.enhancer = enhancer
        self.tracker = tracker if tracker else DefectTracker()

    def process_video(self, video_path, output_path=None, conf_threshold=0.2,
                     frame_interval=1, show_progress=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out = None
        temp_output_path = None
        final_output_path = output_path
        if output_path:
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            temp_output_path = output_path.replace('.mp4', '_temp.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
            print(f"视频写入器初始化: path={temp_output_path}, fourcc=MP4V, fps={fps}, size=({width}x{height}), opened={out.isOpened() if out else False}")
            
            if not out or not out.isOpened():
                temp_output_path = output_path.replace('.mp4', '_temp.avi')
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
                print(f"重试XVID: path={temp_output_path}, opened={out.isOpened() if out else False}")

        results = {
            'total_frames': total_frames,
            'fps': fps,
            'width': width,
            'height': height,
            'frame_results': []
        }

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval != 0:
                frame_count += 1
                continue

            if self.enhancer:
                frame = self.enhancer.enhance(frame)

            detections = self.detector.predict(frame, conf=conf_threshold)

            if self.tracker:
                detections = self.tracker.update(detections)

            result = {
                'frame': frame_count,
                'detections': detections,
                'timestamp': frame_count / fps
            }
            results['frame_results'].append(result)

            if out is not None:
                try:
                    result_frame = visualize_detection(frame, detections)
                    if result_frame is None:
                        print(f"\n警告: visualize_detection返回None, frame_count={frame_count}")
                    else:
                        out.write(result_frame)
                        if frame_count % 10 == 0:
                            print(f"\n已写入帧: {frame_count}")
                except Exception as e:
                    print(f"\n写入帧失败: {e}, frame_count={frame_count}")
                    import traceback
                    traceback.print_exc()

            if show_progress:
                progress = (frame_count / total_frames) * 100
                print(f"\r处理进度: {progress:.1f}% ({frame_count}/{total_frames})", end='')

            frame_count += 1

        print(f"\n处理完成，共处理 {frame_count} 帧")
        cap.release()
        if out is not None:
            try:
                out.release()
                print(f"视频写入器已释放，临时文件: {temp_output_path}")
            except Exception as e:
                print(f"释放视频写入器失败: {e}")

        if temp_output_path and os.path.exists(temp_output_path):
            try:
                print(f"使用imageio-ffmpeg进行H.264编码: {FFMPEG_BIN}")
                cmd = [
                    FFMPEG_BIN, '-y', '-i', temp_output_path,
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-preset', 'ultrafast', '-crf', '23',
                    '-movflags', '+faststart', '-an',
                    output_path
                ]
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=180
                )
                if result.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                    print(f"H.264视频转换成功: {output_path}")
                    os.remove(temp_output_path)
                else:
                    raise RuntimeError(f"H.264转换失败: {result.stderr}")
            except Exception as e:
                print(f"转换视频失败: {e}")
                raise

        results['output_path'] = output_path
        return results

    def process_camera(self, camera_index=0, conf_threshold=0.2,
                       max_frames=None, callback=None):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头: {camera_index}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frame_count = 0
        while True:
            if max_frames and frame_count >= max_frames:
                break

            ret, frame = cap.read()
            if not ret:
                break

            if self.enhancer:
                frame = self.enhancer.enhance(frame)

            detections = self.detector.predict(frame, conf=conf_threshold)

            if self.tracker:
                detections = self.tracker.update(detections)

            if callback:
                should_stop = callback(frame, detections, frame_count)
                if should_stop:
                    break

            frame_count += 1

        cap.release()

    def list_cameras(self, max_index=5):
        available = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                available.append({
                    'index': i,
                    'fps': fps,
                    'resolution': f"{width}x{height}"
                })
                cap.release()
        return available
