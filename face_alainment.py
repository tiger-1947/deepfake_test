import cv2
import numpy as np
from typing import Tuple , List
from face_serector import Face
import pdb
import onnxruntime as ort

xseg2_model_path = "C:\\Users\\PC_User\\facefusion_myself\\model\\xseg_2.onnx"
session_ocu = ort.InferenceSession(xseg2_model_path,  providers = ort.get_available_providers())


# ここでは "arcface_128_v2" テンプレートの例を定義します。
# テンプレートは、学習時に得られた平均的な5点の正規化座標（0～1の値）を、
# 出力サイズ（crop_size）に合わせたピクセル座標に変換するために利用します。
WARP_TEMPLATES = {
    "arcface_128_v2": np.array([
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453]
    ], dtype=np.float32)
}

def estimate_matrix_by_face_landmark_5(face_landmark_5: np.ndarray, warp_template: str, crop_size: Tuple[int, int]) -> np.ndarray:
    """
    推定された5点ランドマークと、指定されたテンプレートに基づき
    アフィン変換行列を求めます。
    
    Args:
        face_landmark_5: 検出された5点ランドマーク。形状は (5,2) の numpy.array。
        warp_template: 使用するテンプレートの名前。ここでは "arcface_128_v2" など。
        crop_size: 出力サイズ (幅, 高さ)。例： (128, 128)
    
    Returns:
        推定されたアフィン変換行列（2×3 の numpy.array）。
    """
    # テンプレート座標を、出力サイズに合わせたピクセル座標に変換する
    template = WARP_TEMPLATES[warp_template] * np.array(crop_size, dtype=np.float32)
    affine_matrix, inliers = cv2.estimateAffinePartial2D(face_landmark_5, template, method=cv2.RANSAC, ransacReprojThreshold=100)
    return affine_matrix

def warp_face_by_face_landmark_5(temp_vision_frame: np.ndarray, face_landmark_5: np.ndarray, warp_template: str, crop_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    入力画像(temp_vision_frame)から、指定された5点ランドマークを元に
    テンプレートに合わせたアフィン変換を行い、顔部分を切り出します。
    
    Args:
        temp_vision_frame: 元の入力画像。通常は BGR の OpenCV 画像。
        face_landmark_5: 検出された5点ランドマーク。形状は (5,2) の numpy.array。
        warp_template: 使用するテンプレート名。例："arcface_128_v2"
        crop_size: 切り出す画像サイズ (幅, 高さ)。例：(128, 128)
    
    Returns:
        (crop_vision_frame, affine_matrix)
          crop_vision_frame: アラインメント後の顔画像（crop_size のサイズ）
          affine_matrix: 使用したアフィン変換行列（2x3 の numpy.array）
    """
    affine_matrix = estimate_matrix_by_face_landmark_5(face_landmark_5, warp_template, crop_size)
    crop_vision_frame = cv2.warpAffine(
        temp_vision_frame, 
        affine_matrix, 
        crop_size, 
        borderMode=cv2.BORDER_REPLICATE, 
        flags=cv2.INTER_AREA
    )
    return crop_vision_frame, affine_matrix


def preprocess_aligned_face(face_img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    位置合わせ済み顔画像を ArcFace モデルの入力に合わせた前処理を行う。
    具体的には、リサイズ、BGR→RGB変換、正規化、チャネル入れ替え、バッチ次元追加を実施する。
    
    Args:
        face_img: 入力画像（BGR形式の位置合わせ済み顔画像）
        target_size: モデルが要求する入力サイズ (幅, 高さ) 例: (112, 112)
    
    Returns:
        前処理済みの画像テンソル。形状は (1, 3, H, W)。
    """
    # 1. リサイズ
    face_img = cv2.resize(face_img, target_size)
    # 2. float32 に変換
    face_img = face_img.astype(np.float32)
    # 3. BGR -> RGB に変換
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    # 4. 正規化: [0,255] の画素値を -1～1 にスケーリング ( (img/127.5)-1 )
    face_img = face_img / 127.5 - 1.0
    # 5. チャネルの順番を (H, W, C) -> (C, H, W)
    face_img = face_img.transpose(2, 0, 1)
    # 6. バッチ次元を追加 → (1, C, H, W)
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

def get_arcface_embedding(face_img: np.ndarray) -> np.ndarray:
    """
    位置合わせ済みの顔画像から ArcFace モデルを用いて顔の埋め込みベクトルを抽出する。
    前処理、推論、flattenおよびL2正規化の処理を行う。
    
    Args:
        face_img: 位置合わせ済みの顔画像（BGR形式）
        target_size: モデル入力サイズ (幅, 高さ) 例: (112, 112)
        
    
    Returns:
        L2正規化された顔の埋め込みベクトル（1次元の numpy.array）
    """

    target_size = (112, 112)

    # 前処理
    input_tensor = preprocess_aligned_face(face_img, target_size)
    
    # ONNX Runtime セッションの生成
    input_name = session_arc.get_inputs()[0].name
    
    # 推論実行
    outputs = session_arc.run(None, {input_name: input_tensor})
    
    # 出力は通常 (1, embedding_dim) の形状 → flatten して1次元ベクトルに
    embedding = outputs[0].flatten()
    
    # L2 正規化
    norm = np.linalg.norm(embedding)
    if norm != 0:
        embedding = embedding / norm
    return embedding

def create_occlusion_mask(crop_vision_frame: np.ndarray) -> np.ndarray:
    """
    位置合わせ済み顔画像から、face_occluder モデルを用いてオクルージョンマスクを生成する。
    
    Args:
        crop_vision_frame: 位置合わせ済み顔画像（BGR形式、numpy.array）
        
    Returns:
        オクルージョンマスク（float32, 値は0〜1）
    """
    # モデルで使用するサイズ（例：256×256）
    model_size = (256, 256)
    # リサイズして前処理（ここではシンプルに 0〜1 にスケール）
    prepare_vision_frame = cv2.resize(crop_vision_frame, model_size)
    prepare_vision_frame = np.expand_dims(prepare_vision_frame, axis=0).astype(np.float32) / 255
    prepare_vision_frame = prepare_vision_frame.transpose(0, 1, 2, 3)
    occlusion_mask = forward_occlude_face(prepare_vision_frame)

    occlusion_mask = np.squeeze(occlusion_mask)
    occlusion_mask = occlusion_mask.clip(0, 1).astype(np.float32)
    occlusion_mask = cv2.resize(occlusion_mask, crop_vision_frame.shape[:2][::-1])
    occlusion_mask = (cv2.GaussianBlur(occlusion_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
    
    return occlusion_mask

def forward_occlude_face(input_tensor: np.ndarray) -> np.ndarray:
    input_name = session_ocu.get_inputs()[0].name
    output = session_ocu.run(None, {input_name: input_tensor})[0]
    return output


# ======== 以下、検出結果からランドマークをインポートしてアラインメントを実施 =========

# ここでは、以前の検出処理で NMS 後の候補（5点ランドマーク）が得られる関数を
# detection_module からインポートする想定です。
# ※ detection_module.py 内には、detect_faces_in_image() や load_model() が定義されているものとします。
from face_detective import load_model, detect_faces_in_image

# 定数（検出用設定）
FACE_DETECTOR_SIZE = (640, 640)
DETECTION_THRESHOLD = 0.5
NMS_THRESHOLD = 0.3  

def main():
    # 入力画像のパス（顔検出を実施する画像）
    input_image_path = "C:\\Users\\PC_User\\facefusion_myself\\input_images_base\\cho_test.jpeg"
    # アラインメント結果の保存先パス
    output_aligned_path = "C:\\Users\\PC_User\\facefusion_myself\\output_images_swap\\aligned_test.jpg"
    
    # モデルのロード（検出用モデル）
    session = load_model("model\\yoloface_8n.onnx")
    # 検出処理を実行し、NMS 後のランドマーク候補を取得
    # detect_faces_in_image() は、(boxes, scores, landmarks, image_all, image_nms) を返すものとします。
    boxes, scores, landmarks, result_image = detect_faces_in_image(session, input_image_path, FACE_DETECTOR_SIZE, DETECTION_THRESHOLD,NMS_THRESHOLD)
    
    if not landmarks:
        print("顔が検出されませんでした")
        return
    
    # NMS 後の候補から、例えば最初の候補を選択（必要に応じて候補の平均なども検討可能）
    from face_serector import get_one_face  
    face = Face(scores,landmarks)

    pre_candidate_landmarks = get_one_face(face)  # これは shape (5,2) の numpy.array であるはず
    candidate_landmarks = pre_candidate_landmarks.landmark_set.get('5/68 or 1/5')
    
    if isinstance(candidate_landmarks, list) and len(candidate_landmarks) == 1:
        candidate_landmarks = candidate_landmarks[0]
    

    
    # 入力画像（元画像）を再読み込み
    img = cv2.imread(input_image_path)
    if img is None:
        print("入力画像の読み込みに失敗しました")
        return
    
    # アラインメント処理（inswapper_128_fp16 用は 128x128、テンプレートは "arcface_128_v2"）
    crop_size = (128, 128)
    warp_template = "arcface_128_v2"
    aligned_face, affine_matrix = warp_face_by_face_landmark_5(img, candidate_landmarks, warp_template, crop_size)
    


    # 位置合わせ済み顔画像のパス（事前に face alignment で生成済み）
    # ArcFace モデルのパス（実際のモデルファイルのパスに変更してください）
    arcface_model_path = "C:\\Users\\PC_User\\facefusion_myself\\model\\arcface_w600k_r50.onnx"
    
    # ArcFace の入力サイズ（ArcFace では 112x112 が一般的）
    target_size = (112, 112)
    
    # 顔特徴量の抽出
    embedding = get_arcface_embedding(aligned_face, arcface_model_path, target_size)

    #マスクの生成
    mask_model_path = "C:\\Users\\PC_User\\facefusion_myself\\model\\xseg_2.onnx"
    output_mask_path = "C:\\Users\\PC_User\\facefusion_myself\\output_images_swap"
    if not output_mask_path.lower().endswith(('.png', '.jpg', '.jpeg')):
        output_mask_path += ".png"

    mask = create_occlusion_mask(aligned_face ,mask_model_path)

    pdb.set_trace()

    cv2.imwrite(output_mask_path, (mask * 255).astype(np.uint8))
    print("Occlusion mask saved to:", output_mask_path)
    cv2.imshow("Occlusion Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

