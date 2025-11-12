import os
import cv2
import numpy as np
import onnxruntime as ort

# ======== 設定パラメータ ========
INPUT_FOLDER = "C:\\Users\\PC_User\\facefusion_myself\\input_images_base"
OUTPUT_FOLDER = "C:\\Users\\PC_User\\facefusion_myself\\output_images_base"
yoloface_model_path = "model\\yoloface_8n.onnx"
FACE_DETECTOR_SIZE = (640, 640)  # モデル入力は 640x640
DETECTION_THRESHOLD = 0.5        # 検出スコアの閾値
NMS_THRESHOLD = 0.3              # NMS の IoU 閾値（例：0.3）

session_yolo = ort.InferenceSession(yoloface_model_path,  providers = ort.get_available_providers())

# ======== モデルのロード ========
def load_model(model_path: str, ) -> ort.InferenceSession:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"モデルファイルが見つかりません: {model_path}")
    session = ort.InferenceSession(model_path, true)
    return session

# ======== 前処理 ========
def prepare_input(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(image, target_size)
    input_tensor = (resized.astype(np.float32) - 127.5) / 128.0
    input_tensor = np.transpose(input_tensor, (2, 0, 1))  # (C,H,W)
    input_tensor = np.expand_dims(input_tensor, axis=0)   # (1,C,H,W)
    return input_tensor

# ======== 推論実行 ========
def run_inference(session: ort.InferenceSession, input_tensor: np.ndarray) -> list[np.ndarray]:
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    return outputs

# ======== 後処理 ========
def postprocess(outputs: list[np.ndarray],
                original_shape: tuple[int, int, int],
                input_size: tuple[int, int],
                threshold: float = 0.5
               ) -> tuple[list[list[int]], list[float], list[np.ndarray]]:
    detection = np.squeeze(outputs[0])  # (20, 8400)
    detection = detection.T             # (8400, 20)

    bounding_boxes = []
    scores = []
    landmarks = []
    orig_h, orig_w = original_shape[:2]
    target_w, target_h = input_size  # (640,640)
    ratio_w = orig_w / target_w
    ratio_h = orig_h / target_h

    for det in detection:
        score = det[4]
        if score > threshold:
            cx, cy, bw, bh = det[:4]
            x1 = (cx - bw/2) * ratio_w
            y1 = (cy - bh/2) * ratio_h
            x2 = (cx + bw/2) * ratio_w
            y2 = (cy + bh/2) * ratio_h

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(orig_w - 1, int(x2))
            y2 = min(orig_h - 1, int(y2))

            bounding_boxes.append([x1, y1, x2, y2])
            scores.append(float(score))

            lm = det[5:20].reshape(5, 3)
            lm_xy = lm[:, :2].copy()
            lm_xy[:, 0] *= ratio_w
            lm_xy[:, 1] *= ratio_h
            landmarks.append(lm_xy.astype(np.int32))

    return bounding_boxes, scores, landmarks

# ======== 非最大抑制（NMS） ========
def apply_nms(bboxes: list[list[int]], scores: list[float],
              score_threshold: float, nms_threshold: float) -> list[int]:
    """
    bboxes: 各バウンディングボックス [x1,y1,x2,y2]
    scores: 各検出のスコア
    score_threshold: NMSの前にスコアでフィルタするための閾値（通常は既に後処理で適用済み）
    nms_threshold: IoU の閾値
    Returns:
      NMSで残ったバウンディングボックスのインデックスのリスト
    """
    # [x, y, width, height] 形式に変換
    boxes = []
    for box in bboxes:
        x, y, x2, y2 = box
        boxes.append([x, y, x2 - x, y2 - y])
    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold)
    if len(indices) > 0:
        indices = indices.flatten().tolist()
    else:
        indices = []
    return indices

# ======== 描画 ========
def draw_detections(image: np.ndarray,
                    boxes: list[list[int]],
                    scores: list[float],
                    landmarks: list[np.ndarray]) -> np.ndarray:
    for box, score, lm in zip(boxes, scores, landmarks):
        cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(image, f"{score:.2f}", (box[0], box[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        for point in lm:
            cv2.circle(image, tuple(point), 2, (0, 0, 255), -1)
    return image

# ======== 1枚画像に対する顔検出関数 ========
def detect_faces_in_image(session: ort.InferenceSession,
                          image_path: str,
                          face_detector_size: tuple[int, int],
                          threshold: float,
                          nms_threshold: float
                         ) -> tuple[list[list[int]], list[float], list[np.ndarray], np.ndarray]:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"画像の読み込みに失敗: {image_path}")

    original_shape = image.shape
    input_tensor = prepare_input(image, face_detector_size)
    outputs = run_inference(session, input_tensor)
    boxes, scores, lm = postprocess(outputs, original_shape, face_detector_size, threshold)

    # NMS で重複候補を排除する
    keep_indices = apply_nms(boxes, scores, threshold, nms_threshold)
    if keep_indices:
        boxes = [boxes[i] for i in keep_indices]
        scores = [scores[i] for i in keep_indices]
        lm = [lm[i] for i in keep_indices]
    else:
        # NMSで何も残らなかった場合はそのまま全候補を使用
        pass

    result_image = draw_detections(image.copy(), boxes, scores, lm)
    return boxes, scores, lm, result_image


# ======== メイン関数 ========
def main():
    detect_faces_in_folder()

if __name__ == "__main__":
    main()