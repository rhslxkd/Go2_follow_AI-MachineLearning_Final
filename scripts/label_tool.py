# 수동 라벨링 도구: 영상을 프레임 단위로 보며 직접 라벨을 붙인다 (자동 라벨 clips.csv 는 읽지 않음 = 블라인드)
#   사용: python scripts/label_tool.py A2            (data/raw_videos/A2.MOV)
#         python scripts/label_tool.py A2 A3 B3      (q 로 저장하고 다음 영상)
#   저장: data/labels/manual/{영상}.csv  (clips.csv 와 같은 열. 다시 열면 이어서 고칠 수 있음)
#   프레임 번호는 p1 과 같은 방식(cv2 로 처음부터 순서대로 읽기) → clips.csv 와 바로 비교 가능 (scripts/compare_manual.py)
#
#   [라벨 붙이기]
#     1 멈춤  2 직진  3 좌회전  4 우회전  5 돌아섬  0 제외   → 지금 프레임부터 그 라벨 시작
#        (이미 열린 라벨이 있으면 바로 앞 프레임에서 닫고 새 라벨을 연다 → space 없이 숫자만 눌러도 됨)
#     space  열린 라벨을 지금 프레임까지(포함) 닫는다
#   [이동]
#     d / a  1프레임 앞/뒤      l / j  10프레임 앞/뒤      p  재생/정지 (재생 중에도 숫자·space 사용 가능)
#     n / m  이전/다음 경계로 점프
#   [고치기]
#     b  가장 가까운 경계를 지금 프레임으로 옮긴다 (라벨이 늦게/일찍 시작했을 때: 맞는 프레임으로 가서 b)
#        경계 = 이 프레임부터 오른쪽 라벨이 시작. 즉 '회전 시작 프레임'에 커서를 두고 b
#     x  커서가 있는 구간을 지운다(라벨 없음)     u  되돌리기     s  저장     c  지금 화면을 PNG 로 (results/figures/)
#     q  저장하고 다음 영상 / 종료      z  저장하고 이전 영상
#   라벨이 없는 프레임은 저장할 때 '제외'가 된다
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "labels" / "manual"
SCALE = 0.4
NAMES = {0: "exclude", 1: "stop", 2: "go", 3: "left", 4: "right", 5: "back"}
COLORS = {-1: (60, 60, 60), 0: (150, 150, 150), 1: (80, 80, 230), 2: (80, 200, 80),
          3: (230, 160, 40), 4: (40, 200, 230), 5: (200, 80, 200)}   # BGR


# ---------------- 라벨 배열 조작 (화면과 분리: 테스트 가능) ----------------
def boundaries(arr):
    """경계 = 라벨이 바뀌는 프레임 (그 프레임부터 새 라벨)"""
    return [i for i in range(1, len(arr)) if arr[i] != arr[i - 1]]


def move_nearest_boundary(arr, c):
    """가장 가까운 경계를 c 로 옮긴다. 경계 b 의 왼쪽 라벨 L, 오른쪽 라벨 R"""
    bs = boundaries(arr)
    if not bs:
        return arr
    b = min(bs, key=lambda x: abs(x - c))
    L, R = arr[b - 1], arr[b]
    a = arr.copy()
    if c < b:
        a[c:b] = R
    elif c > b:
        a[b:c] = L
    return a


def run_at(arr, c):
    s = c
    while s > 0 and arr[s - 1] == arr[c]:
        s -= 1
    e = c
    while e < len(arr) - 1 and arr[e + 1] == arr[c]:
        e += 1
    return s, e


def to_rows(name, arr):
    rows, a = [], 0
    for i in range(1, len(arr) + 1):
        if i == len(arr) or arr[i] != arr[a]:
            lab = NAMES.get(int(arr[a]), "exclude") if arr[a] >= 0 else "exclude"
            rows.append([name, lab, 35, a, i - 1, "self", name[0], "manual"])
            a = i
    return pd.DataFrame(rows, columns=["clip", "class", "camera_height_cm", "start_frame", "end_frame",
                                       "person", "location", "note"])


def from_csv(path, n):
    arr = np.full(n, -1, int)
    inv = {v: k for k, v in NAMES.items()}
    for _, r in pd.read_csv(path).iterrows():
        arr[int(r.start_frame):int(r.end_frame) + 1] = inv[r["class"]]
    return arr


# ---------------- 화면 ----------------
def load_video(name):
    cap = cv2.VideoCapture(str(ROOT / "data" / "raw_videos" / f"{name}.MOV"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.99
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


def put(img, txt, xy, scale=0.55, color=(255, 255, 255)):
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def timeline(arr, c, open_seg, w, zoom=None):
    """전체(zoom=None) 또는 커서 ±zoom 프레임 띠"""
    h = 26
    bar = np.zeros((h, w, 3), np.uint8)
    n = len(arr)
    lo, hi = (0, n) if zoom is None else (max(0, c - zoom), min(n, c + zoom + 1))
    span = max(hi - lo, 1)
    for i in range(lo, hi):
        x0, x1 = int((i - lo) / span * w), int((i - lo + 1) / span * w)
        lab = arr[i]
        if open_seg and open_seg[1] <= i <= c:
            lab = open_seg[0]
        bar[4:, x0:max(x1, x0 + 1)] = COLORS[int(lab)]
    for b in boundaries(arr):
        if lo <= b < hi:
            x = int((b - lo) / span * w)
            bar[:, x] = (255, 255, 255)
    xc = int((c - lo + 0.5) / span * w)
    cv2.line(bar, (xc, 0), (xc, h), (0, 0, 255), 2)
    return bar


def label_clip(name):
    """반환: +1 = 다음 영상, -1 = 이전 영상. 창 닫기·Ctrl+C 는 저장하고 프로그램 종료"""
    frames, fps = load_video(name)
    n = len(frames)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.csv"
    arr = from_csv(path, n) if path.exists() else np.full(n, -1, int)
    print(f"{name}: {n} 프레임, {fps:.2f} fps" + (" (기존 수동 라벨 불러옴)" if path.exists() else ""))
    st = dict(arr=arr, c=0, play=False, open=None, hist=[])    # open = (라벨, 시작 프레임)

    def close(a, end):
        lab, s0 = st["open"]
        a = a.copy()
        a[min(s0, end):max(s0, end) + 1] = lab
        return a

    def commit(a):
        st["hist"].append(st["arr"].copy())
        st["arr"] = a

    def save():
        if st["open"]:
            commit(close(st["arr"], st["c"]))
            st["open"] = None
        to_rows(name, st["arr"]).to_csv(path, index=False)
        print(f"  저장: {path.relative_to(ROOT)}")

    def draw():
        arr, c, op = st["arr"], st["c"], st["open"]
        img = frames[c].copy()
        w = img.shape[1]
        cur = int(arr[c])
        put(img, f"{name}  frame {c}/{n - 1}  {c / fps:.2f}s", (8, 24))
        put(img, f"label: {NAMES[cur] if cur >= 0 else '-'}", (8, 48), color=COLORS[cur])
        if op:
            put(img, f"REC {NAMES[op[0]]} from {op[1]}", (8, 72), color=(0, 0, 255))
        for j, (lab, txt) in enumerate([(1, "1 stop"), (2, "2 go"), (3, "3 left"), (4, "4 right"), (5, "5 back"), (0, "0 excl")]):
            put(img, txt, (8 + 70 * j, img.shape[0] - 30), 0.45, COLORS[lab])     # 색 = 아래 타임라인 색
        put(img, "spc close  b bound  n/m jump  x del  u undo  s save  c shot  q/z next/prev",
            (8, img.shape[0] - 8), 0.33)
        st["view"] = np.vstack([img, timeline(arr, c, op, w), timeline(arr, c, op, w, zoom=45)])
        cv2.imshow("label_tool", st["view"])

    draw()
    try:
        while True:
            # 짧게 기다리며 돈다: 그래야 터미널 Ctrl+C 와 창 닫기가 먹는다
            k = cv2.waitKey(max(1, int(1000 / fps)) if st["play"] else 30) & 0xFF
            if cv2.getWindowProperty("label_tool", cv2.WND_PROP_VISIBLE) < 1:
                save()
                raise SystemExit
            c = st["c"]
            if k == 255:                    # 키 없음
                if not st["play"]:
                    continue
                st["c"] = c + 1
                if st["c"] >= n - 1:
                    st["play"] = False
            elif k in map(ord, "012345"):
                if st["open"] and c > st["open"][1]:
                    commit(close(st["arr"], c - 1))
                st["open"] = (k - ord("0"), c)
            elif k == ord(" "):
                if st["open"]:
                    commit(close(st["arr"], c))
                    st["open"] = None
            elif k == ord("b"):
                commit(move_nearest_boundary(st["arr"], c))
            elif k == ord("x"):
                s0, e0 = run_at(st["arr"], c)
                a = st["arr"].copy()
                a[s0:e0 + 1] = -1
                commit(a)
            elif k == ord("u") and st["hist"]:
                st["arr"] = st["hist"].pop()
            elif k == ord("s"):
                save()
            elif k == ord("c"):     # 보고서용 화면 캡처
                shot = ROOT / "results" / "figures" / f"label_tool_{name}_{c}.png"
                shot.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(shot), st["view"])
                print(f"  캡처: {shot.relative_to(ROOT)}")
            elif k in (ord("q"), ord("z")):
                save()
                cv2.destroyWindow("label_tool")
                return -1 if k == ord("z") else 1
            elif k == ord("p"):
                st["play"] = not st["play"]
            elif k in (ord("n"), ord("m")):
                bs = boundaries(st["arr"])
                cand = [x for x in bs if x < c] if k == ord("n") else [x for x in bs if x > c]
                if cand:
                    st["c"] = cand[-1] if k == ord("n") else cand[0]
                st["play"] = False
            elif k in map(ord, "adlj"):
                st["c"] = c + {"d": 1, "a": -1, "l": 10, "j": -10}[chr(k)]
                st["play"] = False
            st["c"] = max(0, min(n - 1, st["c"]))
            draw()
    except KeyboardInterrupt:
        print("\nCtrl+C: 지금 영상을 저장하고 종료")
        save()
        raise SystemExit


if __name__ == "__main__":
    names, i = sys.argv[1:], 0
    while 0 <= i < len(names):   # Ctrl+C: 지금 영상을 저장하고 종료 (label_clip 안에서 처리)
        i = max(0, i + label_clip(names[i]))     # q: 다음(+1), z: 이전(-1). 첫 영상에서 z 는 같은 영상을 다시 연다

