import cv2
import numpy as np
import onnxruntime as ort
from typing import Tuple

arcface_model_path = "C:\\Users\\PC_User\\facefusion_myself\\model\\arcface_w600k_r50.onnx"
session_arc = ort.InferenceSession(arcface_model_path,  providers = ort.get_available_providers())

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

def get_arcface_embedding(face_img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    位置合わせ済みの顔画像から ArcFace モデルを用いて顔の埋め込みベクトルを抽出する。
    前処理、推論、flattenおよびL2正規化の処理を行う。
    
    Args:
        face_img: 位置合わせ済みの顔画像（BGR形式）
        model_path: ArcFace の ONNX モデルファイルのパス
        target_size: モデル入力サイズ (幅, 高さ) 例: (112, 112)
    
    Returns:
        L2正規化された顔の埋め込みベクトル（1次元の numpy.array）
    """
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

def main():
    # 位置合わせ済み顔画像のパス（事前に face alignment で生成済み）
    aligned_face_path = "C:\\Users\\PC_User\\facefusion_myself\\output_images_swap\\aligned_face.jpg"
    # ArcFace モデルのパス（実際のモデルファイルのパスに変更してください）
    arcface_model_path = "model\\arcface.onnx"
    # ArcFace の入力サイズ（ArcFace では 112x112 が一般的）
    target_size = (112, 112)
    
    # 画像の読み込み
    face_img = cv2.imread(aligned_face_path)
    if face_img is None:
        raise FileNotFoundError(f"位置合わせ済み顔画像が見つかりません: {aligned_face_path}")
    
    # 顔特徴量の抽出
    embedding = get_arcface_embedding(face_img, arcface_model_path, target_size)
    
    print("抽出された顔の埋め込みベクトル:")
    print(embedding)
    print("埋め込み次元:", embedding.shape[0])
    
if __name__ == "__main__":
    main()
