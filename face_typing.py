import numpy as np
from typing import NewType

# NumPy 配列で表現される画像データを示す型エイリアス
VisionFrame = np.ndarray

# マスクも NumPy 配列で表現されるので同様に定義
Mask = np.ndarray

# アフィン変換行列も NumPy 配列として定義
Matrix = np.ndarray