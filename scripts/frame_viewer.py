# 라벨 경계 수동 확인용 뷰어: 화면에 프레임 번호를 띄워 회전 시작·끝 프레임을 직접 적는다
#   프레임 번호는 p1_create_raw_keypoints.py 와 같은 방식(cv2 로 처음부터 순서대로 읽기)이라 clips.csv 와 바로 비교된다
#   사용: python scripts/frame_viewer.py A2          (data/raw_videos/A2.MOV)
#   키: space 재생/정지, d / a = 1프레임 앞/뒤, l / j = 10프레임 앞/뒤, q = 다음 영상(종료)
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
SCALE = 0.4     # 1080x1920 → 432x768 (메모리에 전부 올림)


def load(name):
    cap = cv2.VideoCapture(str(ROOT / "data" / "raw_videos" / f"{name}.MOV"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] > f.shape[0]:   # 아이폰 세로 영상인데 회전 정보가 적용 안 돼 누워 있으면 세운다 (표시만, 프레임 번호는 그대로)
            f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
        frames.append(cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))
    cap.release()
    return frames, fps


def main():
    for name in sys.argv[1:]:
        frames, fps = load(name)
        print(f"{name}: {len(frames)} 프레임, {fps:.2f} fps")
        i, play = 0, False
        while True:
            img = frames[i].copy()
            txt = f"{name}  frame {i}  ({i / fps:.2f}s)"
            cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("frame_viewer", img)
            k = cv2.waitKey(int(1000 / fps) if play else 0) & 0xFF
            if k == ord("q"):
                break
            elif k == ord(" "):
                play = not play
            elif k == ord("d"):
                i, play = i + 1, False
            elif k == ord("a"):
                i, play = i - 1, False
            elif k == ord("l"):
                i, play = i + 10, False
            elif k == ord("j"):
                i, play = i - 10, False
            elif play:
                i += 1
            i = max(0, min(len(frames) - 1, i))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
