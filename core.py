import cv2
import numpy as np
from typing import Tuple , List
from face_serector import Face
import pdb
import onnxruntime as ort



#　関数名：preprocess 一枚の事前ディテクティブの呼び出し（sourse画像用）


# 動画をフレーム単位に分ける処理（）


main 

#ソースフェイスの顔の特徴量抽出するために、5点とります→1個選んで→顔クロップをして→位置合わせ済みの画像から特徴量を抽出したものを用意＆クロップした顔画像の用意をする



for()
# ターゲットフェイスの5点ランドマークを抽出

face = face()

# face_swap関数に引数として渡す。ソース画像は一回の処理でずっと使いまわせるので変数保存して使いまわす

# face_swap関数は入れ替えた画像をアウトプット出だすようになるので、ひたすらこの処理を動画のフレーム枚数分処理していくだけである

