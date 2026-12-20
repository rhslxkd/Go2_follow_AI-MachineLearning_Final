import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) # 아이폰 세로 영상이면 90
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    pose_model = mp_pose.Pose(static_image_mode = False, model_complexity=2, smooth_landmarks=True, 
                              enable_segmentation=False, min_detection_confidence = 0.5,
                              min_tracking_confidence=0.5) # 영상마다 모델을 새로 만든다 (앞 영상의 추적 상태가 넘어오지 않게)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = height = 0
    pose_rows = []
    uv_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if rot == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) # 90이면 시계 방향으로 90도 돌려 세운다
        height, width = frame.shape[:2] # 화면 크기

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks and res.pose_landmarks:
            lm2d = res.pose_landmarks.landmark
            if lm2d[0].y > (lm2d[23].y + lm2d[24].y) / 2:   # 화면에서 코가 엉덩이보다 아래 = 몸이 뒤집혀 잡힘
                pose_model.reset()  # 추적을 끊고 다음 프레임에서 다시 검출
                frame_idx += 1
                pbar.update(1)
                continue    # 뒤집힌 프레임은 저장하지 않음
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
            # 같은 프레임의 2D 화면 좌표
            uv_rows.append([[lm.x, lm.y] for lm in res.pose_landmarks.landmark])

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
        
    pose_model.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy(),
             uv=np.array(uv_rows, dtype=np.float32), # (검출 프레임 수, 33, 2)
             fps=fps, width=width, height=height, # 메타데이터
             total_frames=frame_idx) # 실제로 읽은 프레임 수
    print(f"Saved 3D keypoints → {out_path}")

def main():
        for path in sorted(glob(f"{RAW_VIDEO_DIR}/*.MOV")):      # 폴더의 영상을 전부 훑는다
            name = os.path.basename(path)[:-4]
            if os.path.exists(f"{RAW_KEYPOINT_DIR}/{name}.npz"):
                continue                                         
            extract_3d_keypoints(path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
