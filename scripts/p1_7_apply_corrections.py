# 사람 검수 반영: clips_draft.csv 에서 검수로 고친 영상만 구간을 통째로 바꿔 clips.csv 를 만든다
#   고친 이유는 note 에 남긴다 (보고서 5쪽: 초안 대비 몇 개 영상·몇 프레임을 고쳤나)
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_signals import signals, ROOT

LABEL_DIR = os.path.join(ROOT, "data", "labels")

# 영상: [(라벨, 시작, 끝, 고친 이유)]. 프레임 번호는 원본 영상 기준, 끝 포함
CORRECTIONS = {
    "A4": [("stop", 0, 59, ""), ("go", 60, 98, ""), ("stop", 99, 150, ""),
           ("go", 151, 183, "수정: 대본에 없는 걸음(속도 0.7 m/s)이 멈춤에 묻혀 있었음"),
           ("stop", 184, 255, ""), ("go", 256, 293, ""), ("stop", 294, 368, ""), ("go", 369, 406, ""),
           ("stop", 407, 500, ""), ("exclude", 501, 542, "")],
    "B4": [("stop", 0, 96, ""), ("go", 97, 140, ""), ("stop", 141, 236, ""), ("go", 237, 316, ""),
           ("stop", 317, 431, ""), ("exclude", 432, 450, "수정: 끝의 워치 누르는 움직임")],
    "C2": [("stop", 0, 88, ""), ("go", 89, 121, ""), ("left", 122, 145, ""), ("go", 146, 173, ""),
           ("left", 174, 194, ""), ("go", 195, 218, ""), ("left", 219, 237, ""), ("go", 238, 325, ""),
           ("exclude", 326, 353, "수정: 대본에 없는 오른쪽 틀기(-80 deg/s). 확신이 없어 제외"),
           ("stop", 354, 448, "")],
    "C5": [("stop", 0, 76, ""), ("go", 77, 162, ""), ("stop", 163, 193, ""),
           ("back", 194, 312, "수정: 다가와 멈춘 312까지만 돌아섬"),
           ("stop", 313, 361, ""),
           ("exclude", 362, 421, "수정: 서 있는데 몸통 yaw가 +145/-90 deg/s로 튐. 마주볼 때 좌우가 뒤바뀐 검출로 봄"),
           ("stop", 422, 474, "")],
    "D2": [("stop", 0, 67, ""), ("go", 68, 135, ""),
           ("left", 136, 198, "수정: 5걸음 둥근 회전 전체(각속도 15 deg/s 이상이 이어지는 136~198)"),
           ("go", 199, 297, ""), ("stop", 298, 402, ""), ("exclude", 403, 425, "")],
    "E2": [("stop", 0, 81, ""), ("go", 82, 147, ""), ("stop", 148, 174, ""), ("left", 175, 197, ""),
           ("go", 198, 226, ""), ("stop", 227, 264, ""), ("left", 265, 286, ""), ("go", 287, 352, ""),
           ("stop", 353, 422, ""), ("exclude", 423, 467, "수정: 마지막 정지 중 대본에 없는 걸음(0.5 m/s)"),
           ("stop", 468, 521, "")],
    "D4": [("stop", 0, 83, ""), ("go", 84, 152, ""),
           ("left", 153, 176, "수정: 본인 확인 6초쯤 왼쪽 꺾음. 경계는 각속도 15 deg/s 이상 구간(5.1~5.9초)"),
           ("go", 177, 239, ""),
           ("stop", 240, 339, "수정: 본인 확인 8초 정지. 4.5 m라 거리 떨림으로 속도가 0.3~0.5로 보임"),
           ("go", 340, 389, "수정: 본인은 12초 출발로 봄. 속도가 0.5를 넘는 340(11.3초)부터로 둠"),
           ("stop", 390, 440, "수정: 본인 확인 13초 마지막 정지"),
           ("exclude", 441, 501, "수정: 정지 뒤 몸을 트는 움직임(워치 조작으로 추정)")],
}


def turn_end(name, a, b):
    s = signals(name)
    fr = s["frames"]
    i0, i1 = np.searchsorted(fr, a), np.searchsorted(fr, b) + 1
    y = s["yaw"][i0:i1] - s["yaw"][i0]
    j = np.argmax(np.abs(y) >= 150) if (np.abs(y) >= 150).any() else np.argmax(np.abs(y))
    return int(fr[i0 + j])


def main():
    draft = pd.read_csv(f"{LABEL_DIR}/clips_draft.csv")
    out = []
    for clip, g in draft.groupby("clip", sort=False):
        if clip not in CORRECTIONS:
            out.append(g)
            continue
        rows = []
        for lab, a, b, why in CORRECTIONS[clip]:
            note = f"turn_end={turn_end(clip, a, b)}" if lab == "back" else ""
            note = "; ".join(x for x in [note, why] if x)
            rows.append([clip, lab, 35, a, b, "self", clip[0], note])
        out.append(pd.DataFrame(rows, columns=draft.columns))
    df = pd.concat(out, ignore_index=True)
    # 검사: 영상마다 구간이 빈틈·겹침 없이 0 ~ 마지막 프레임을 덮는가
    for clip, g in df.groupby("clip", sort=False):
        n = int(np.load(f"{ROOT}/data/raw_keypoints/{clip}.npz")["total_frames"])
        st, en = g.start_frame.to_numpy(), g.end_frame.to_numpy()
        assert st[0] == 0 and en[-1] == n - 1 and (st[1:] == en[:-1] + 1).all(), f"{clip} 구간 오류"
    df.to_csv(f"{LABEL_DIR}/clips.csv", index=False)
    print(f"clips.csv: {len(df)} 구간, 수정한 영상 {sorted(CORRECTIONS)}")


if __name__ == "__main__":
    main()
