from typing import List, Optional
import numpy as np

# ここでは Face オブジェクトが以下の属性を持つと仮定します:
# - score_set: 辞書形式で、例えば {'detector': float} の検出スコアが格納されている
# - landmark_set: 辞書形式で、'5/68' キーに 5点ランドマーク (numpy.array, shape=(5,2)) が格納されている
# ※ 実際の FaceFusion の Face クラスに合わせて修正してください


class Face:
    def __init__(self, 
                 score: Optional[float] = None, 
                 landmarks: Optional[np.ndarray] = None, 
                 embedding: Optional[np.ndarray] = None):
        self.score_set = {'detector': score} if score is not None else {}
        self.landmark_set = {'5/68 or 1/5': landmarks} if landmarks is not None else {}
        self.embedding = embedding  # デフォルトは None


def get_one_face(faces: List, order: Optional[str] = None) -> Optional:
    """
    検出候補の Face オブジェクトのリストから、検出スコアが最も高い候補を返す関数です。
    フィルタリング済みの候補リストが空の場合は None を返します。
    
    Args:
        faces: Face オブジェクトのリスト（各候補は、score_set や landmark_set を持つ）
        order: 必要に応じて選別順序のオプション（今回は使用しません）
    
    Returns:
        最も高い検出スコアを持つ Face オブジェクト、または候補がなければ None
    """
    if not isinstance(faces, (list, tuple)):
        faces = [faces]
    if not faces:
        return None
    # 検出スコアを face.score_set['detector'] として取得
    best_face = max(faces, key=lambda face: face.score_set.get('detector', 0))
    return best_face

def main():
    detect_get_one_face()



