# 라벨 초안: 대본이 주는 라벨 순서를 신호(속도, 몸통 yaw)에 맞춰 경계를 찾는다
#   출력: data/labels/clips_draft.csv (구간 하나가 한 줄, 프레임 번호는 원본 영상 기준)
#   이것은 '초안'이다. 사람이 data/labels/check/*.png 로 확인·수정한 것이 data/labels/clips.csv 가 된다
#   라벨 기준 (보고서 5쪽):
#     멈춤 = 속도 < V,  직진 = 속도 ≥ V,  좌·우회전 = 몸통 각속도가 R 이상인 동안 (몸통 기준, 제자리 틀기 포함)
#     돌아섬 = 180° 돌기 시작 ~ 다가와 멈추기 직전,  시작 3초 = 멈춤,  등 돌림·대본 밖·화면 밖 = 제외
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_signals import signals, ROOT

LABEL_DIR = os.path.join(ROOT, "data", "labels")
V = 0.3     # m/s. 시작 3초 정지의 상위 5% 0.13, 직진 대본 걷는 속도의 하위 5% 0.53 사이
R = 30.0    # deg/s. 멈춤·직진이 허용하는 몸통 흔들림. 직진 대본에서 각속도의 상위 5% 27, 상위 1% 32
R_TURN = 15.0   # deg/s. 회전 라벨이 붙기 시작하는 각속도. 5걸음에 90° 도는 둥근 회전이 약 30°/s 라서 R 보다 낮게 둔다
MIN_LEN = {"stop": 9, "go": 9, "left": 6, "right": 6, "back": 15, "exclude": 15}   # 프레임

# 대본 (촬영 대본 페이지와 같음). F 는 대본 A
SCRIPTS = {
    "A": [["w","s"], ["w","t-","w","t-","w","s"], ["w","a+","w","s"], ["w","s","w","s","w","s"], ["w","u","s"]],
    "B": [["w","s"], ["w","t-","w","s"], ["w","t+","w","t+","w","t+","w","s"], ["w","s","w","s"],
          ["w","u","s","f","w","u","s"]],
    "C": [["w","s"], ["w","t-","w","t-","w","t-","w","s"], ["w","s","t+","w","s","t+","w","s"],
          ["w","s","w","s"], ["w","s","u","s"]],
    "D": [["w","s"], ["w","a-","w","s"], ["w","t+","w","t+","w","s"], ["w","t-","w","s","w","s"], ["w","u","s"]],
    "E": [["w","s","w","s"], ["w","s","t-","w","s","t-","w","s"], ["w","t+","w","s"],
          ["w","s","w","s","w","s","u","s"], ["w","u","s","f","w","u","s"]],
}
SCRIPTS["F"] = SCRIPTS["A"]   # 테스트: 본인, 장소 F, 대본 A
SCRIPTS["G"] = SCRIPTS["D"]   # 테스트: 본인, 장소 G, 대본 D
SCRIPTS["P"] = SCRIPTS["A"]   # 테스트: 다른 사람, 장소 F, 대본 A
# 도전 세트 H: 12/13 결과(회전을 늦고 짧게 알아챔, 먼 거리 흔들림, 가짜 돌아섬)를 본 뒤 약점을 겨냥해 만든 대본. G·P 와 따로 보고
SCRIPTS["H"] = [["w", "t-", "w", "s"],                       # ① 꺾고 오래 걷기
                ["w", "t-", "w", "t+", "w", "t-", "w", "s"],  # ② 지그재그
                ["w", "t+", "w", "s", "t-", "u", "s"],         # ③ 먼 거리 회전 + 돌아섬
                ["w", "s", "w", "s", "t-", "w", "s"],          # ④ 멈칫 + 제자리 회전
                ["w", "u", "s", "f", "w", "s"]]                # ⑤ 돌아섬 직후 출발
OP2LAB = {"w": "go", "s": "stop", "t-": "left", "a-": "left", "t+": "right", "a+": "right", "u": "back", "f": "exclude"}


def label_order(name):
    seq = ["stop"] + [OP2LAB[o] for o in SCRIPTS[name[0]][int(name[1]) - 1]]   # 시작 3초 = 멈춤
    return [l for i, l in enumerate(seq) if i == 0 or l != seq[i - 1]]


def frame_costs(s):
    """프레임마다 각 라벨이 신호와 어긋나는 정도 (0 = 잘 맞음)"""
    v, r, vz = s["v"], s["rate"], s["vz"]
    over = lambda x, ref: np.clip(x / ref, 0, 3)     # 기준을 넘은 정도 (기준값 단위, 최대 3)
    turning = over(np.abs(r) - R, R)
    return {
        "stop": over(v - V, V) + turning,
        "go": over(V - v, V) + 0.5 * turning,
        "left": over(R_TURN - r, R_TURN),
        "right": over(R_TURN + r, R_TURN),
        "back": np.minimum(over(R - np.abs(r), R), over(vz + V, V)),   # 돌고 있거나 다가오는 중
        "exclude": np.full(len(v), 0.3),     # 대본에 있는 등 돌림
        "tail": np.full(len(v), 0.3),        # 마지막 정지 뒤 대본 밖 구간 (없으면 길이 0)
    }


def align(order, cost):
    """대본 순서를 지키며 총 어긋남이 가장 작은 경계 (동적 계획법)"""
    T = len(cost["stop"])
    labs = order + ["tail"]
    INF = 1e18
    C = np.full((len(labs) + 1, T + 1), INF)
    C[0, 0] = 0
    back = np.zeros((len(labs) + 1, T + 1), int)
    for k, lab in enumerate(labs, 1):
        E = np.concatenate([[0], np.cumsum(cost[lab])])
        m = 0 if lab == "tail" else MIN_LEN[lab]
        best, arg = INF, 0
        for t in range(T + 1):
            s = t - m
            if s >= 0 and C[k - 1, s] - E[s] < best:
                best, arg = C[k - 1, s] - E[s], s
            C[k, t] = best + E[t]
            back[k, t] = arg
    bounds, t = [], T
    for k in range(len(labs), 0, -1):
        s = back[k, t]
        bounds.append((labs[k - 1], s, t))
        t = s
    return [b for b in reversed(bounds) if b[2] > b[1]], C[len(labs), T] / T


def draft(name):
    s = signals(name)
    segs, score = align(label_order(name), frame_costs(s))
    lab = np.empty(len(s["v"]), object)
    for l, a, b in segs:
        lab[a:b] = "exclude" if l == "tail" else l
    lab[s["off"]] = "exclude"        # 몸 일부가 화면 밖 (A3 끝)
    # 화면 밖 처리로 생긴 5프레임 미만 조각은 제외에 붙인다
    i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        if j - i < 5 and ((i > 0 and lab[i - 1] == "exclude") or (j < len(lab) and lab[j] == "exclude")):
            lab[i:j] = "exclude"
        i = j
    return s, lab, score


def to_rows(name, s, lab):
    fr, rows, a = s["frames"], [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[a]:
            note = ""
            if lab[a] == "back":    # 180° 끝 프레임 (돌아섬 범위를 바꿀 때 씀)
                y = s["yaw"][a:i] - s["yaw"][a]
                j = np.argmax(np.abs(y) >= 150) if (np.abs(y) >= 150).any() else np.argmax(np.abs(y))
                note = f"turn_end={fr[a + j]}"
            rows.append([name, lab[a], 35, int(fr[a]), int(fr[i - 1]), "other" if name[0] == "P" else "self", name[0], note])
            a = i
    return rows


def main():
    rows, scores = [], {}
    for name in [f"{p}{i}" for p in "ABCDEFGPH" for i in range(1, 6)
                 if os.path.exists(os.path.join(ROOT, "data", "raw_keypoints", f"{p}{i}.npz"))]:
        s, lab, score = draft(name)
        rows += to_rows(name, s, lab)
        scores[name] = score
    os.makedirs(LABEL_DIR, exist_ok=True)
    df = pd.DataFrame(rows, columns=["clip","class","camera_height_cm","start_frame","end_frame","person","location","note"])
    df.to_csv(f"{LABEL_DIR}/clips_draft.csv", index=False)
    print("평균 어긋남 (클수록 대본과 신호가 안 맞음):")
    print(" ".join(f"{k}:{v:.2f}" for k, v in scores.items()))
    return df, scores


if __name__ == "__main__":
    main()
