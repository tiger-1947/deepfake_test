import cv2
import numpy as np
from typing import Tuple, List
import pdb
import onnxruntime as ort
import os

from face_alainment import warp_face_by_face_landmark_5, create_occlusion_mask
from face_recognizer import get_arcface_embedding
from face_helper import paste_back
from model_helper import get_static_model_initializer
from pixel_boost import implode_pixel_boost, explode_pixel_boost
from ffmpeg import extract_frames, assemble_frames_to_video

from face_detective import load_model, detect_faces_in_image
from face_serector import Face, get_one_face

from face_typing import VisionFrame, Mask, Matrix

# グローバル変数としてモデルパスを定義（必要に応じて設定）
FACE_DETECTOR_SIZE = (640, 640)
DETECTION_THRESHOLD = 0.5
NMS_THRESHOLD = 0.3

# 元データの場所
input_source_path = "C:\\Users\\PC_User\\facefusion_myself\\input_sourse\\suji2.jpg"
input_target_path = "C:\\Users\\PC_User\\facefusion_myself\\input_target\\cho_video.mp4"

#ターゲットデータのフレーム保存先と、変換後のフレーム保存先
input_target_flame = "C:\\Users\\PC_User\\facefusion_myself\\input_target_flame"
output_swapper_flame = "C:\\Users\\PC_User\\facefusion_myself\\output_images_swap"

#変換後フレームの再構築保存先
output_movie = "C:\\Users\\PC_User\\facefusion_myself\\output_movie"

# 各モデルのパス
yoloface_model_path = "model\\yoloface_8n.onnx"
inswapper_model_path = "C:\\Users\\PC_User\\facefusion_myself\\model\\inswapper_128.onnx"


#アラインメント処理の入力サイズ
crop_size = (128, 128)

# ArcFace の入力サイズ（一般的には 112x112）
target_size = (112, 112)

#wrapテンプレート名
warp_template = "arcface_128_v2"

# テンプレートデータ
WARP_TEMPLATES = {
	"arcface_128_v2": np.array([
		[0.36167656, 0.40387734],
		[0.63696719, 0.40235469],
		[0.50019687, 0.56044219],
		[0.38710391, 0.72160547],
		[0.61507734, 0.72034453]
	], dtype=np.float32)
}


session_yolo = ort.InferenceSession(yoloface_model_path,  providers = ort.get_available_providers())
session_swap = ort.InferenceSession(inswapper_model_path,  providers = ort.get_available_providers())


def swap_face(source_face: Face, target_face: Face, temp_vision_frame: np.ndarray) -> np.ndarray:
    # モデル設定やテンプレート取得
    model_template = "arcface_128_v2"  # 例: 'arcface_128_v2'
    model_size = (128, 128)            # 例: (128, 128)
    pixel_boost_size = (256, 256)      # 選択可能な解像度 (例: '256x256')
    pixel_boost_total = pixel_boost_size[0] // model_size[0]

    landmark = target_face.landmark_set.get('5/68 or 1/5')[0]

    # ターゲット側の顔位置合わせ
    crop_vision_frame, affine_matrix = warp_face_by_face_landmark_5(
        temp_vision_frame,
        landmark,
        model_template,
        pixel_boost_size
    )

    crop_masks = []

    # マスク生成（inswapper 用モデルパスを使用）
    mask = create_occlusion_mask(crop_vision_frame)
    crop_masks.append(mask)

    

    # Pixel Boost の処理（implosion → 各ブロックでの変換 → explosion）
    temp_vision_frames = []
    pixel_boost_frames = implode_pixel_boost(crop_vision_frame, pixel_boost_total, model_size)
    for frame in pixel_boost_frames:
        # 前処理後のパッチを作成してから、forward_swap_face でソースの特徴を適用する
        preprocessed_frame = prepare_crop_frame(frame)
        transformed_frame = forward_swap_face(source_face, preprocessed_frame)
        transformed_frame = normalize_crop_frame(transformed_frame)
        temp_vision_frames.append(transformed_frame)
    transformed_face = explode_pixel_boost(temp_vision_frames, pixel_boost_total, model_size, pixel_boost_size)

    

    # 変換後の顔を元の画像にブレンドして合成
    result_frame = paste_back(temp_vision_frame, transformed_face, mask, affine_matrix)
    return result_frame


def forward_swap_face(source_face: Face, crop_vision_frame: np.ndarray) -> np.ndarray:
    face_swapper_inputs = {}
    source_embedding = prepare_source_embedding(source_face)
    target_input = crop_vision_frame
    

    face_swapper_inputs = {
        'source': source_embedding,  # (1, embedding_dim)
        'target': target_input         # (1, 3, H, W)
    }


    output = session_swap.run(None, face_swapper_inputs)
    
    # 出力は通常 (1, C, H, W) → [0][0] で (C, H, W) を取得
    
    crop_vision_frame = output[0][0]
    return crop_vision_frame


def prepare_source_embedding(source_face: Face) -> np.ndarray:
    model_path = inswapper_model_path
    model_initializer = get_static_model_initializer(model_path)
    source_embedding = source_face.embedding.reshape((1, -1))
    source_embedding = np.dot(source_embedding, model_initializer) / np.linalg.norm(source_embedding)
    return source_embedding
    


def prepare_crop_frame(crop_vision_frame: np.ndarray) -> np.ndarray:
    model_mean = [0.0, 0.0, 0.0]  # 使用するモデルによって変わる
    model_standard_deviation = [1.0, 1.0, 1.0]  # 使用するモデルによって変わる

    crop_vision_frame = crop_vision_frame[:, :, ::-1] / 255.0
    crop_vision_frame = (crop_vision_frame - model_mean) / model_standard_deviation
    crop_vision_frame = crop_vision_frame.transpose(2, 0, 1)
    crop_vision_frame = np.expand_dims(crop_vision_frame, axis=0).astype(np.float32)
    return crop_vision_frame


def normalize_crop_frame(crop_vision_frame: np.ndarray) -> np.ndarray:
    model_mean = [0.0, 0.0, 0.0]  # 使用するモデルによって変わる
    model_standard_deviation = [1.0, 1.0, 1.0]  # 使用するモデルによって変わる

    crop_vision_frame = crop_vision_frame.transpose(1, 2, 0)
    crop_vision_frame = crop_vision_frame.clip(0, 1)
    crop_vision_frame = crop_vision_frame[:, :, ::-1] * 255
    return crop_vision_frame




def main():
    # YOLOFace を使ってソース画像から顔検出を実行
    boxes, scores, landmarks, result_image = detect_faces_in_image(
        session_yolo,
        input_source_path,
        FACE_DETECTOR_SIZE,
        DETECTION_THRESHOLD,
        NMS_THRESHOLD
    )
    if not landmarks:
        print("顔が検出されませんでした")
        return

    # ソース用の Face オブジェクトを作成（detect_faces_in_image の結果を使用）
    source_face = Face(score=scores, landmarks=landmarks)

    # NMS 後の候補から、例えば最初の候補を選択
    pre_candidate_landmarks = get_one_face(source_face)  # Face オブジェクトの一部が得られる
    candidate_landmarks = pre_candidate_landmarks.landmark_set.get('5/68 or 1/5')
    if isinstance(candidate_landmarks, list) and len(candidate_landmarks) == 1:
        candidate_landmarks = candidate_landmarks[0]

    # 入力画像（元画像）を再読み込み
    img = cv2.imread(input_source_path)
    if img is None:
        print("入力画像の読み込みに失敗しました")
        return

    # アラインメント処理（inswapper_128_fp16 用は 128x128、テンプレートは "arcface_128_v2"）
    aligned_face, affine_matrix = warp_face_by_face_landmark_5(
        img, candidate_landmarks, warp_template, crop_size
    )

    # 顔特徴量の抽出
    embeddings = get_arcface_embedding(aligned_face, target_size)

    source_face.embedding = embeddings

    #ターゲット動画のフレーム分割
    extract_frames(input_target_path, input_target_flame)
    frame_files = sorted([f for f in os.listdir(input_target_flame)])

    result_frames = []
    count = 0

    for frame_file in frame_files:
        frame_file_path = os.path.join(input_target_flame, frame_file)

        # ターゲットの顔検出（例として1枚）
        boxes, scores, landmarks, result_image = detect_faces_in_image(
            session_yolo,
            frame_file_path,
            FACE_DETECTOR_SIZE,
            DETECTION_THRESHOLD,
            NMS_THRESHOLD
        )
        target_face = Face(score=scores, landmarks=landmarks)

        image_target = cv2.imread(frame_file_path)
        if image_target is None:
            print("ターゲット画像の読み込みに失敗しました")
            return

        pre_candidate_landmarks = get_one_face(target_face)  # Face オブジェクトの一部を取得
        candidate_landmarks = pre_candidate_landmarks.landmark_set.get('5/68 or 1/5')
        if isinstance(candidate_landmarks, list) and len(candidate_landmarks) == 1:
            candidate_landmarks = candidate_landmarks[0].astype(np.float32)

        # ターゲット用の Face オブジェクトにランドマークを設定
        target_face.landmarks = candidate_landmarks[0]
        
        # swap_face を実行
        result = swap_face(source_face, target_face, image_target)

        result_frames.append(result)

        count = count + 1

        print(count)

    # 結果画像を保存または表示
    for index, result in enumerate(result_frames, start=1):
        filename = os.path.join(output_swapper_flame, f"{index:06d}.png")
        cv2.imwrite(filename, result)


    assemble_frames_to_video(output_swapper_flame, output_movie)


if __name__ == "__main__":
    main()
