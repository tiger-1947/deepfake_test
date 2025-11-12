import os
import cv2
import subprocess

def extract_frames(video_path: str, output_dir: str) -> None:
    """
    動画ファイルからフレームレートを自動取得し、ffmpeg を使ってフレームを抽出する。
    
    Args:
        video_path (str): 入力動画ファイルのパス
        output_dir (str): 抽出したフレームの保存先ディレクトリ
    """
    # OpenCV を用いて動画ファイルから FPS を取得
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"動画ファイル {video_path} を開けませんでした。")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    # 出力ディレクトリがなければ作成
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # ffmpeg コマンドの組み立て
    # 例: ffmpeg -i input_video.mp4 -vf fps=<fps> output_dir/frame_%04d.png
    command = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps={fps}",
        os.path.join(output_dir, "frame_%04d.png")
    ]
    
    try:
        subprocess.run(command, check=True)
        print(f"フレーム抽出完了。出力先: {output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg 実行中にエラーが発生しました: {e}")



def assemble_frames_to_video(frames_dir: str, output_video_path: str, fps: float = 30.0) -> None:
    """
    ffmpegを使ってフレーム画像群を1つの動画ファイルに再統合する。

    Args:
        frames_dir (str): フレーム画像が格納されたディレクトリ
        output_video_path (str): 出力する動画ファイルパス
        fps (float): 再生フレームレート（例: 25.0）
    """
    # フレームファイルのパターン（frame_0001.png, frame_0002.png ... を想定）
    frame_pattern = os.path.join(frames_dir,"%06d.png")

    # ffmpegコマンドを組み立て
    # 例: ffmpeg -framerate 25 -i frames_dir/frame_%04d.png -c:v libx264 -pix_fmt yuv420p output.mp4
    command = [
        "ffmpeg",
        "-start_number", "1",
        "-framerate", str(fps),
        "-i", frame_pattern,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        output_video_path
    ]

    try:
        subprocess.run(command, check=True)
        print(f"フレームを動画に再統合しました: {output_video_path}")
    except subprocess.CalledProcessError as e:
        print(f"動画再統合中にエラーが発生しました: {e}")


if __name__ == "__main__":
    frames_dir = "C:\\Users\\PC_User\\facefusion_myself\\output_images_swap"  # 入力動画ファイルのパスに変更してください
    output_dir = "C:\\Users\\PC_User\\facefusion_myself\\output_movie.mp4"    # 抽出先ディレクトリ1
    assemble_frames_to_video(frames_dir, output_dir)


