import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import cv2
import numpy as np
from ultralytics import YOLO
import json
import time
from sklearn.metrics import pairwise_distances

class YoloDepthPublisher(Node):
    def __init__(self):
        super().__init__('yolo_depth_publisher')

        self.enable_main_display = True
        self.enable_debug_windows = True

        # Model yolu
        self.model = YOLO("/home/tezcan/Downloads/best.pt")
        self.get_logger().info("YOLO modeli yüklendi (conf >= 0.7).")

        self.latest_depth = None
        self.depth_viz = None
        self.last_published_sign_info = {}
        self.rgb_w = None
        self.rgb_h = None

        self.confirmation_threshold = 4
        self.tracked_signs = {}
        self.next_sign_id = 0
        self.max_distance_px = 75
        self.tracker_cleanup_s = 2.0
        self.time_threshold_s = 8.0

        # Engel Tespiti Parametreleri
        self.num_slots = 8
        self.obstacle_depth_threshold = 1.5
        self.obstacle_pixel_ratio = 0.15

        self.direction_classes = {
            "saga_donulmez", "sola_donulmez", "soldan_gidiniz", "sagdan_gidiniz",
            "ileriden_sola_mecburi_yon", "ileriden_saga_mecburi_yon",
            "saga_mecburi_yon", "sola_mecburi_yon",
            "ileri_ve_saga_mecburi_yon", "ileri_ve_sola_mecburi_yon"
        }
        self.sign_correction_map = {
            "sola_donulmez":    {"SOL": "sola_donulmez", "SAĞ": "saga_donulmez"},
            "saga_donulmez":    {"SOL": "sola_donulmez", "SAĞ": "saga_donulmez"},
            "soldan_gidiniz":   {"SOL": "soldan_gidiniz", "SAĞ": "sagdan_gidiniz"},
            "sagdan_gidiniz":   {"SOL": "soldan_gidiniz", "SAĞ": "sagdan_gidiniz"},
            "ileriden_sola_mecburi_yon": {"SOL": "ileriden_saga_mecburi_yon", "SAĞ": "ileriden_sola_mecburi_yon"},
            "ileriden_saga_mecburi_yon": {"SOL": "ileriden_saga_mecburi_yon", "SAĞ": "ileriden_sola_mecburi_yon"},
            "sola_mecburi_yon": {"SOL": "sola_mecburi_yon", "SAĞ": "saga_mecburi_yon"},
            "saga_mecburi_yon": {"SOL": "sola_mecburi_yon", "SAĞ": "saga_mecburi_yon"},
            "ileri_ve_sola_mecburi_yon": {"SOL": "ileri_ve_saga_mecburi_yon", "SAĞ": "ileri_ve_sola_mecburi_yon"},
            "ileri_ve_saga_mecburi_yon": {"SOL": "ileri_ve_saga_mecburi_yon", "SAĞ": "ileri_ve_sola_mecburi_yon"},
        }
        self.pixel_threshold = 0.02

        self.park_sign_classes = {"park", "parkYasak"}

        self.create_subscription(Image, '/camera/camera/depth/image_rect_raw', self.depth_cb, 10)
        self.create_subscription(Image, '/camera/camera/color/image_raw', self.rgb_cb, 10)
        self.pub = self.create_publisher(String, '/astrid/perception/traffic_sign', 10)

    def depth_cb(self, msg: Image):
        try:
            if msg.encoding == '16UC1':
                depth_raw = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
                depth_m = depth_raw.astype(np.float32) / 1000.0
            elif msg.encoding == '32FC1':
                depth_m = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
            else:
                return
            self.latest_depth = depth_m

            if self.enable_main_display:
                depth_norm = cv2.normalize(depth_m, None, 0, 255, cv2.NORM_MINMAX)
                depth_u8 = depth_norm.astype(np.uint8)
                self.depth_viz = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
        except Exception as e:
            self.get_logger().error(f"Depth okunamadı: {e}")
            self.latest_depth = None

    def detect_obstacles_per_slot(self, depth_map, rgb_w, rgb_h):
        dh, dw = depth_map.shape
        obstacles = {}
        slot_width_px = rgb_w / self.num_slots

        for slot in range(self.num_slots):
            x_start = int(slot * slot_width_px)
            x_end   = int((slot + 1) * slot_width_px)
            sx = dw / float(rgb_w)
            dx_start = max(0, int(x_start * sx))
            dx_end   = min(dw, int(x_end * sx))

            slot_depth = depth_map[:, dx_start:dx_end]
            valid_mask = np.isfinite(slot_depth) & (slot_depth > 0.01)
            valid_pixels = slot_depth[valid_mask]

            if valid_pixels.size == 0:
                obstacles[slot] = False
                continue

            close_pixels = np.sum(valid_pixels < self.obstacle_depth_threshold)
            ratio = close_pixels / valid_pixels.size
            obstacles[slot] = (ratio > self.obstacle_pixel_ratio)
        return obstacles

    def process_special_sign(self, frame_bgr, box, name):
        try:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            sign_roi = frame_bgr[y1:y2, x1:x2]
            if sign_roi.size == 0: return None

            final_mask_for_moments = None
            hsv_roi = cv2.cvtColor(sign_roi, cv2.COLOR_BGR2HSV)

            if name in {"saga_donulmez", "sola_donulmez"}:
                lower_red1 = np.array([0, 120, 70]);  upper_red1 = np.array([10, 255, 255])
                lower_red2 = np.array([170, 120, 70]); upper_red2 = np.array([180, 255, 255])
                red_mask_raw = cv2.bitwise_or(cv2.inRange(hsv_roi, lower_red1, upper_red1), cv2.inRange(hsv_roi, lower_red2, upper_red2))
                contours, _ = cv2.findContours(red_mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours: return None
                largest_contour = max(contours, key=cv2.contourArea)
                outer_mask = np.zeros(sign_roi.shape[:2], dtype=np.uint8)
                cv2.drawContours(outer_mask, [largest_contour], -1, 255, -1)
                clean_red_mask = red_mask_raw.copy()
                clean_red_mask[outer_mask == 0] = 0
                final_mask_for_moments = cv2.bitwise_not(clean_red_mask)
            else:
                blue_mask = (cv2.inRange(hsv_roi, (90, 40, 40), (140, 255, 255)) | cv2.inRange(hsv_roi, (190, 40, 40), (260, 255, 255)))
                contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours: return None
                largest_contour = max(contours, key=cv2.contourArea)
                outer_mask = np.zeros_like(blue_mask)
                cv2.drawContours(outer_mask, [largest_contour], -1, 255, -1)
                cleaned_mask = blue_mask.copy()
                cleaned_mask[outer_mask == 0] = 255
                final_mask_for_moments = cleaned_mask

            if final_mask_for_moments is None: return None

            top_half_signs = {"sola_donulmez", "saga_donulmez", "ileriden_sola_mecburi_yon", "ileriden_saga_mecburi_yon"}
            if name in top_half_signs:
                y_mid = final_mask_for_moments.shape[0] // 2
                mask_to_analyze = final_mask_for_moments[0:y_mid, :]
            else:
                mask_to_analyze = final_mask_for_moments

            if mask_to_analyze.size == 0: return None
            M = cv2.moments(mask_to_analyze)
            if M["m00"] == 0: return None
            cX = int(M["m10"] / M["m00"])
            normalized_offset = (cX - (mask_to_analyze.shape[1] // 2)) / (mask_to_analyze.shape[1] / 2)

            if normalized_offset < -self.pixel_threshold: return "SOL"
            elif normalized_offset > self.pixel_threshold: return "SAĞ"
            else: return None
        except Exception:
            return None

    def filter_overlapping_boxes(self, boxes, iou_threshold=0.3):
        if len(boxes) == 0: return []
        boxes_array = np.array([b.xyxy[0].cpu().numpy() for b in boxes])
        confidences = np.array([b.conf[0].item() for b in boxes])
        order = confidences.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(boxes_array[i, 0], boxes_array[order[1:], 0])
            yy1 = np.maximum(boxes_array[i, 1], boxes_array[order[1:], 1])
            xx2 = np.minimum(boxes_array[i, 2], boxes_array[order[1:], 2])
            yy2 = np.minimum(boxes_array[i, 3], boxes_array[order[1:], 3])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            intersection = w * h
            area_i = (boxes_array[i, 2] - boxes_array[i, 0]) * (boxes_array[i, 3] - boxes_array[i, 1])
            area_j = (boxes_array[order[1:], 2] - boxes_array[order[1:], 0]) * (boxes_array[order[1:], 3] - boxes_array[order[1:], 1])
            iou = intersection / (area_i + area_j - intersection)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        return [boxes[i] for i in keep]

    def is_conflicting_signs(self, sign_list):
        current_sign_names = [s[0] for s in sign_list]
        direction_pairs = [("soldan_gidiniz", "sagdan_gidiniz"), ("sola_donulmez", "saga_donulmez"),
                           ("ileriden_sola_mecburi_yon", "ileriden_saga_mecburi_yon"), ("sola_mecburi_yon", "saga_mecburi_yon"),
                           ("ileri_ve_sola_mecburi_yon", "ileri_ve_saga_mecburi_yon")]
        for a, b in direction_pairs:
            if a in current_sign_names and b in current_sign_names: return True
        return False

    def rgb_cb(self, msg: Image):
        if self.latest_depth is None: return
        try:
            if msg.encoding == 'rgb8':
                rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
                frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif msg.encoding == 'bgr8':
                frame_bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            else:
                frame_bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))[:, :, :3]
        except Exception:
            return

        self.rgb_h, self.rgb_w = frame_bgr.shape[:2]
        current_time = time.time()
        results = self.model(frame_bgr, device='cpu', imgsz=640, conf=0.7, iou=0.5, verbose=False)

        obstacles_by_slot = self.detect_obstacles_per_slot(self.latest_depth, self.rgb_w, self.rgb_h)

        current_detections = []
        filtered_boxes = self.filter_overlapping_boxes(results[0].boxes)
        for box in filtered_boxes:
            x_c, y_c = box.xywh[0][:2].cpu().numpy()
            name = self.model.names[int(box.cls[0].item())]
            if name in self.direction_classes:
                direction = self.process_special_sign(frame_bgr, box, name)
                if direction: name = self.sign_correction_map.get(name, {}).get(direction, name)
            current_detections.append({'pos': (x_c, y_c), 'name': name, 'box': box})

        unmatched_detections = list(range(len(current_detections)))
        if len(self.tracked_signs) > 0 and len(current_detections) > 0:
            tracked_positions = np.array([t['pos'] for t in self.tracked_signs.values()])
            current_positions = np.array([d['pos'] for d in current_detections])
            distances = pairwise_distances(tracked_positions, current_positions)
            used_detections = set()
            for track_idx, track_id in enumerate(self.tracked_signs.keys()):
                dists = distances[track_idx]
                dists[list(used_detections)] = np.inf
                if np.all(dists == np.inf): continue
                det_idx = np.argmin(dists)
                if dists[det_idx] < self.max_distance_px:
                    detection = current_detections[det_idx]
                    if self.tracked_signs[track_id]['name'] == detection['name']: self.tracked_signs[track_id]['count'] += 1
                    else:
                        self.tracked_signs[track_id]['name'] = detection['name']
                        self.tracked_signs[track_id]['count'] = 1
                    self.tracked_signs[track_id]['pos'] = detection['pos']
                    self.tracked_signs[track_id]['last_seen'] = current_time
                    used_detections.add(det_idx)
                    if det_idx in unmatched_detections: unmatched_detections.remove(det_idx)

        for det_idx in unmatched_detections:
            detection = current_detections[det_idx]
            self.tracked_signs[self.next_sign_id] = {'pos': detection['pos'], 'name': detection['name'], 'count': 1, 'last_seen': current_time}
            self.next_sign_id += 1

        signs_to_publish_info = []
        for track_id, track_data in self.tracked_signs.items():
            if track_data['count'] >= self.confirmation_threshold:
                if (track_id in self.last_published_sign_info and (current_time - self.last_published_sign_info[track_id]) < self.time_threshold_s): continue
                dh, dw = self.latest_depth.shape
                sx, sy = dw / float(self.rgb_w), dh / float(self.rgb_h)
                x_c, y_c = track_data['pos']
                xd, yd = int(x_c * sx), int(y_c * sy)
                if not (0 <= xd < dw and 0 <= yd < dh): continue
                dist = float(self.latest_depth[yd, xd])
                published_dist = dist + 1.055
                if np.isfinite(dist) and 0.01 < published_dist <= 12.0:
                    signs_to_publish_info.append([track_data['name'], round(published_dist, 2), track_id])

        park_signs_enriched = []
        other_signs = []
        if signs_to_publish_info:
            for sign_name, dist, track_id in signs_to_publish_info:
                if sign_name in self.park_sign_classes:
                    x_c = self.tracked_signs[track_id]['pos'][0]
                    slot_idx = min(int(x_c / (self.rgb_w / self.num_slots)), self.num_slots - 1)
                    park_signs_enriched.append([sign_name, dist, slot_idx])
                else:
                    other_signs.append([sign_name, dist])

        # Engelleri ekle (bölmede levha yoksa)
        for slot_idx in range(self.num_slots):
            if obstacles_by_slot.get(slot_idx, False):
                slot_has_sign = any(s[2] == slot_idx for s in park_signs_enriched)
                if not slot_has_sign:
                    dh, dw = self.latest_depth.shape
                    sx = dw / float(self.rgb_w)
                    x_start = int(slot_idx * (self.rgb_w / self.num_slots) * sx)
                    x_end   = min(dw, int((slot_idx + 1) * (self.rgb_w / self.num_slots) * sx))
                    slot_depth_vals = self.latest_depth[:, x_start:x_end]
                    valid = slot_depth_vals[np.isfinite(slot_depth_vals) & (slot_depth_vals > 0.01)]
                    obs_dist = round(float(np.median(valid)) + 1.055, 2) if valid.size > 0 else 1.0
                    park_signs_enriched.append(["obstacle", obs_dist, slot_idx])

        other_conflicting = self.is_conflicting_signs([[s[0], s[1]] for s in other_signs])
        if not other_conflicting:
            all_data = park_signs_enriched + [[s[0], s[1]] for s in other_signs]
            if all_data:
                msg_out = String()
                msg_out.data = json.dumps(all_data)
                self.pub.publish(msg_out)
                for _, _, track_id in signs_to_publish_info:
                    self.last_published_sign_info[track_id] = current_time

        expired_ids = [tid for tid, tdata in self.tracked_signs.items() if current_time - tdata['last_seen'] > self.tracker_cleanup_s]
        for tid in expired_ids:
            if tid in self.tracked_signs: del self.tracked_signs[tid]
            if tid in self.last_published_sign_info: del self.last_published_sign_info[tid]

        if self.enable_main_display:
            vis_rgb = results[0].plot()
            for track_id, data in self.tracked_signs.items():
                x, y = data['pos']
                color = (0, 255, 0) if data['count'] >= self.confirmation_threshold else (0, 255, 255)
                cv2.putText(vis_rgb, f"ID:{track_id} {data['name']} [{data['count']}]", (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            slot_w = self.rgb_w / self.num_slots
            for slot_idx in range(self.num_slots):
                if obstacles_by_slot.get(slot_idx, False):
                    sx1, sx2 = int(slot_idx * slot_w), int((slot_idx + 1) * slot_w)
                    cv2.rectangle(vis_rgb, (sx1, 0), (sx2, self.rgb_h), (0, 0, 255), 2)
                    cv2.putText(vis_rgb, f"ENGEL S{slot_idx+1}", (sx1 + 5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imshow("YOLO RGB with Tracker", vis_rgb)
            cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = YoloDepthPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()
