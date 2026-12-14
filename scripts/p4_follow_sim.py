# 라벨로 따라가기 (위에서 본 2D 시뮬레이션): 분류기 예측 → 큐 → 가상 Go2
#   로봇은 사람 위치를 보지 않는다. 오직 분류기가 낸 라벨(큐)만으로 움직인다 → 분류가 틀리면 로봇이 틀리게 움직이는 것이 그대로 보인다
#   사용: python scripts/p4_follow_sim.py --name exp4_yaw --seed 0 --clips F1 F2 F3 F4 F5
#   출력: results/follow/{clip}.mp4 (애니메이션), results/follow/{clip}.png (전체 경로), results/follow/queue_{clip}.csv
#   1) 큐에 넣기: 같은 라벨이 K 프레임 연속, 확신도 CONF 이상일 때만 새 항목 (깜빡임 방지, 과거만 씀)
#      항목 = (라벨, 그때 사람이 경로를 몇 m 걸었나)
#   2) 꺼내 쓰기 (시각이 아니라 자리 기준): 로봇은 사람 출발점보다 GAP m 뒤(카메라 자리)에서 출발한다
#      좌·우회전: 로봇이 사람이 꺾은 자리(경로 길이 + GAP)에 오면 / 멈춤·직진·돌아섬: 로봇이 그 자리의 GAP m 뒤에 오면
#   3) 명령: 직진 = 속도 V_GO 전진, 회전 = 각속도 W_TURN 으로 돌며 전진, 멈춤 = 정지, 돌아섬 = 후진
#      V_GO, W_TURN 은 학습 영상(A~E)에서 잰 중앙값. 테스트 영상에서 재지 않는다
#   라벨에는 크기(몇 도 꺾나)가 없으므로 로봇 경로가 사람 경로에서 벌어진다 → 고칠 대상이 아니라 '라벨 다섯 개로 따라갈 때의 한계'로 보여 준다
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shutil
import matplotlib
matplotlib.use("Agg")
if shutil.which("ffmpeg") is None:      # 시스템 ffmpeg 가 없으면 pip 의 imageio-ffmpeg 에 든 ffmpeg 를 쓴다 (requirements.txt)
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
import matplotlib.pyplot as plt
from matplotlib import animation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, TRAIN_PLACES, RESULTS_DIR, load_frames

ROOT = Path(__file__).resolve().parent.parent
FPS = 29.99
K, CONF, GAP = 6, 0.5, 2.0
TAIL = 4.0     # 영상이 끝난 뒤 더 시뮬레이션하는 시간 (초)
COL = {"stop": "#9e9e9e", "go": "#4c78a8", "left": "#54a24b", "right": "#e45756", "back": "#b279a2", "-": "#ffffff"}


def smooth(x, w=15):
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def train_medians(clips):
    """학습 영상(A~E)의 직진 속도 중앙값(m/s)과 회전 구간 각속도 중앙값(deg/s)"""
    v_go, w_turn = [], []
    for n, c in clips.items():
        if n[0] not in TRAIN_PLACES:
            continue
        lab = c["label"]
        X, Z = smooth(c["root_traj"][:, 0]), smooth(c["root_traj"][:, 2])
        v = np.hypot(np.gradient(X), np.gradient(Z)) * FPS
        yaw = smooth(np.degrees(np.unwrap(np.radians(c["yaw"]))), 21)
        w = np.abs(np.gradient(yaw)) * FPS
        v_go += list(v[lab == CLASSES.index("go")])
        w_turn += list(w[(lab == CLASSES.index("left")) | (lab == CLASSES.index("right"))])
    return float(np.median(v_go)), float(np.median(w_turn))


def build_queue(pred, conf):
    """프레임 예측 → 큐 항목 [(프레임, 라벨)]. 같은 라벨 K 프레임 연속 + 확신도 CONF 이상일 때만"""
    q, cur, run, lab0 = [], None, 0, None
    for t, (p, c) in enumerate(zip(pred, conf)):
        if p == "-" or c < CONF:
            run, lab0 = 0, None
            continue
        run = run + 1 if p == lab0 else 1
        lab0 = p
        if run == K and p != cur:
            q.append((t, p))
            cur = p
    return q


def simulate(clip, pred, conf, v_go, w_turn):
    """큐를 두 종류로 나눠 실행한다
    자리 항목(직진·좌·우회전): 로봇이 사람이 그 행동을 시작한 자리(경로 길이 + GAP)에 오면 실행. 회전은 예측이 회전이던 시간만큼 돈다
    사건 항목(멈춤·돌아섬·다시 출발): 순서를 기다리지 않는다
      멈춤 = 로봇이 그 자리의 GAP m 뒤에 오면 정지 (사람이 그 전에 다시 걸으면 취소)
      돌아섬 = 바로 후진 / 멈춤·돌아섬 뒤의 직진 = 바로 다시 출발 (남은 자리 항목은 이어서 실행)"""
    T = len(pred)
    X, Z = smooth(clip["root_traj"][:, 0], 15), smooth(clip["root_traj"][:, 2], 15) + 1.0   # 카메라 거리 (p1_3 의 1 m 오프셋 복원)
    step = np.hypot(np.diff(X), np.diff(Z))
    step[step < 0.005] = 0.0                                   # 서 있을 때의 위치 떨림(프레임당 0.5 cm 미만)은 걸음으로 치지 않음
    s_p = np.concatenate([[0], np.cumsum(step)])               # 사람이 걸은 경로 길이
    q = build_queue(pred, conf)
    items = []
    for j, (t, l) in enumerate(q):
        t_next = q[j + 1][0] if j + 1 < len(q) else t + int(0.5 * FPS)
        items.append(dict(t=t, lab=l, s=s_p[t], dur=(t_next - t) / FPS, prev=q[j - 1][1] if j else None))
    loc = [it for it in items if it["lab"] in ("go", "left", "right")]
    rx, rz, th, s_r = 0.0, 0.0, 0.0, 0.0      # 로봇: 카메라 자리, 정면(+Z), 걸은 길이
    state, mode, turn_left = "stop", "go", 0.0  # state: stop / move / back,  mode: 움직일 때 go / left / right
    pending_stop, li, ei = None, 0, 0
    R, CMD = [], []
    dt = 1 / FPS
    for t in range(T + int(TAIL * FPS)):     # 영상이 끝난 뒤에도 로봇은 큐를 끝까지 실행한다
        # 사건 항목 (시각 순서)
        while ei < len(items) and items[ei]["t"] <= t:
            it = items[ei]
            if it["lab"] == "stop":
                if state == "back":
                    state = "stop"                      # 후진 중 사람이 멈추면 바로 정지
                else:
                    pending_stop = it["s"]
            elif it["lab"] == "back":
                state, pending_stop = "back", None
            elif it["lab"] in ("go", "left", "right") and (state in ("stop", "back") or pending_stop is not None):
                state, pending_stop = "move", None        # 사람이 다시 걷기 시작 → 바로 출발 (멈춤 취소)
            ei += 1
        if pending_stop is not None and s_r >= pending_stop - 0.05:
            state, pending_stop = "stop", None
        # 자리 항목 (로봇 위치 순서)
        if state == "move":
            while li < len(loc) and loc[li]["t"] <= t and s_r >= loc[li]["s"] + GAP - 0.05:
                mode = loc[li]["lab"]
                turn_left = loc[li]["dur"] if mode != "go" else 0.0
                li += 1
            if mode in ("left", "right"):
                th += (-1 if mode == "left" else 1) * np.radians(w_turn) * dt
                turn_left -= dt
                if turn_left <= 0:
                    mode = "go"
            rx += v_go * np.sin(th) * dt
            rz += v_go * np.cos(th) * dt
            s_r += v_go * dt
        elif state == "back":
            rx -= v_go * np.sin(th) * dt
            rz -= v_go * np.cos(th) * dt
        R.append((rx, rz, th))
        CMD.append(mode if state == "move" else state)
    return X, Z, np.array(R), CMD, items


def simulate_replay(clip, pred, conf, v_go, w_turn):
    """라벨 시간선 → 가상 경로 → 로봇이 경로 길이로 GAP m 뒤에서 그 경로를 그대로 따라간다
    1) 시간선: 큐 항목마다 (라벨, 시작, 끝). 회전은 예측이 회전이었던 시간 전체가 남는다
    2) 가상 경로: 시간선을 학습 영상에서 잰 속도(v_go)·각속도(w_turn)로 적분 = '라벨로 추측한 사람 경로' (사람 위치는 안 씀)
       돌아섬 = 가상 사람이 지나온 경로를 되짚어 온다
    3) 로봇: 가상 경로 위에서 '가상 사람이 걸은 길이 - GAP' 지점을 따라간다 (최대 속도 1.5 v_go, 뒤로도 같은 경로로)"""
    T = len(pred)
    X, Z = smooth(clip["root_traj"][:, 0], 15), smooth(clip["root_traj"][:, 2], 15) + 1.0
    step = np.hypot(np.diff(X), np.diff(Z))
    step[step < 0.005] = 0.0
    s_p = np.concatenate([[0], np.cumsum(step)])
    q = build_queue(pred, conf)
    items = []
    for j, (t, l) in enumerate(q):
        t_next = q[j + 1][0] if j + 1 < len(q) else T
        items.append(dict(t=t, lab=l, s=s_p[t], dur=(t_next - t) / FPS, prev=q[j - 1][1] if j else None))
    dt = 1 / FPS
    N = T + int(TAIL * FPS)
    # 2) 가상 경로: 경로 점들(path)과 각 시각의 가상 사람 경로 길이(s_v)
    lab_t = np.array(["stop"] * N, dtype=object)
    for it in items:
        lab_t[it["t"]:] = it["lab"]
    path = [(0.0, GAP, 0.0)]          # 가상 사람은 로봇(카메라)보다 GAP m 앞에서 출발: (x, z, th)
    s_v = np.zeros(N)
    cur = 0.0
    for t in range(N):
        l = lab_t[t] if t < T else "stop"   # 영상이 끝나면 가상 사람은 선다
        x, z, th = path[-1]
        if l in ("go", "left", "right"):
            th += (0 if l == "go" else (-1 if l == "left" else 1)) * np.radians(w_turn) * dt
            path.append((x + v_go * np.sin(th) * dt, z + v_go * np.cos(th) * dt, th))
            cur += v_go * dt
        elif l == "back":
            cur = max(0.0, cur - v_go * dt)   # 지나온 경로를 되짚어 온다
        s_v[t] = cur
    path = np.array(path)
    L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))])
    # 로봇 경로 = 카메라(0,0)에서 가상 사람 출발점까지 직선 GAP m + 가상 경로
    def at(sr):
        if sr <= GAP:
            return 0.0, sr, 0.0
        u = sr - GAP
        k = min(np.searchsorted(L, u), len(L) - 1)
        return path[k, 0], path[k, 1], path[k, 2]
    R, CMD, s_r = [], [], 0.0
    vmax = 1.5 * v_go * dt
    for t in range(N):
        target = s_v[t]                       # 로봇 경로 길이 기준: 가상 사람 위치(= s_v + GAP) 에서 GAP 뒤
        prev = s_r
        s_r = float(np.clip(target, s_r - vmax, s_r + vmax))
        x, z, th = at(s_r)
        R.append((x, z, th))
        d = s_r - prev
        dth = R[-1][2] - (R[-2][2] if len(R) > 1 else 0.0)
        CMD.append("stop" if abs(d) < 1e-4 else "back" if d < 0 else "left" if dth < -1e-4 else "right" if dth > 1e-4 else "go")
    return X, Z, np.array(R), CMD, items


def simulate_after(clip, pred, conf, v_go, w_turn):
    """사후 재생 (실시간 추종 아님): 사람이 영상을 다 걸은 뒤, 로봇이 사람의 출발점에서 라벨 시간선을 처음부터 끝까지 재생한다
    2 m 간격 제약이 없으므로 모든 동작이 실행된다. 로봇 경로와 사람 경로의 차이 = 라벨 다섯 개에 담긴 경로 정보의 한계"""
    T = len(pred)
    X, Z = smooth(clip["root_traj"][:, 0], 15), smooth(clip["root_traj"][:, 2], 15) + 1.0
    step = np.hypot(np.diff(X), np.diff(Z))
    step[step < 0.005] = 0.0
    s_p = np.concatenate([[0], np.cumsum(step)])
    q = build_queue(pred, conf)
    items = [dict(t=t, lab=l, s=s_p[t], dur=((q[j + 1][0] if j + 1 < len(q) else T) - t) / FPS) for j, (t, l) in enumerate(q)]
    lab_t = np.array(["stop"] * T, dtype=object)
    for it in items:
        lab_t[it["t"]:] = it["lab"]
    dt = 1 / FPS
    R, CMD = [], []
    for t in range(T):                       # 1단계: 사람이 걷는 동안 로봇은 카메라 자리에서 기다린다
        R.append((0.0, 0.0, 0.0))
        CMD.append("wait")
    x, z, th = X[0], Z[0], 0.0               # 2단계: 사람의 출발점에서 라벨 시간선을 재생
    for t in range(T):
        l = lab_t[t]
        if l in ("go", "left", "right"):
            th += (0 if l == "go" else (-1 if l == "left" else 1)) * np.radians(w_turn) * dt
            x, z = x + v_go * np.sin(th) * dt, z + v_go * np.cos(th) * dt
        elif l == "back":
            x, z = x - v_go * np.sin(th) * dt, z - v_go * np.cos(th) * dt
        R.append((x, z, th))
        CMD.append(l)
    for t in range(int(1.0 * FPS)):          # 끝에 1초 정지
        R.append((x, z, th))
        CMD.append("stop")
    return X, Z, np.array(R), CMD, items


def render(name, truth, pred, conf, X, Z, R, CMD, items, out, video=True):
    n_ext = len(R) - len(pred)
    truth = np.concatenate([truth, ["(video ended)"] * n_ext])
    pred = np.concatenate([pred, ["-"] * n_ext])
    conf = np.concatenate([conf, np.zeros(n_ext)])
    X = np.concatenate([X, np.full(n_ext, X[-1])])
    Z = np.concatenate([Z, np.full(n_ext, Z[-1])])
    T = len(R)
    t = np.arange(T) / FPS
    lim_x = max(2.0, np.abs(np.concatenate([X, R[:, 0]])).max() + 0.5)
    lim_z = (min(-0.5, R[:, 1].min() - 0.3), max(Z.max(), R[:, 1].max()) + 0.5)
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_axes([0.06, 0.08, 0.5, 0.86])
    tx = fig.add_axes([0.6, 0.08, 0.38, 0.86])
    tx.axis("off")
    ax.set_xlim(-lim_x, lim_x)
    ax.set_ylim(*lim_z)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m, + = right)")
    ax.set_ylabel("z (m, away from start)")
    ax.plot(X, Z, color="#bbbbbb", lw=1, ls="--", label="person path (recovered)")
    pp, = ax.plot([], [], "o", color="k", ms=9, label="person")
    rp, = ax.plot([], [], color="#ff7f0e", lw=2, label="Go2 path (labels only)")
    rd, = ax.plot([], [], marker=(3, 0, 0), color="#ff7f0e", ms=14, ls="")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"{name}: Go2 follows the classifier's labels, not the person", fontsize=10)
    info = tx.text(0, 1, "", va="top", family="monospace", fontsize=9)

    def draw(i):
        pp.set_data([X[i]], [Z[i]])
        rp.set_data(R[:i + 1, 0], R[:i + 1, 1])
        rd.set_data([R[i, 0]], [R[i, 1]])
        rd.set_marker((3, 0, -np.degrees(R[i, 2])))
        qs = [f"{'>' if j == max([k for k, it in enumerate(items) if it['t'] <= i], default=-1) else ' '} "
              f"{it['t'] / FPS:5.1f}s {it['lab']:5s} at {it['s']:.1f} m" for j, it in enumerate(items) if it["t"] <= i]
        info.set_text(f"t = {t[i]:5.2f} s\n\ntruth : {truth[i]}\npred  : {pred[i]} ({conf[i]:.2f})\nGo2   : {CMD[i]}\n\n"
                      f"queue (label, where):\n" + "\n".join(qs[-12:]))
        return pp, rp, rd, info

    out.mkdir(parents=True, exist_ok=True)
    draw(T - 1)
    fig.savefig(out / f"{name}.png", dpi=120)
    if video:
        ani = animation.FuncAnimation(fig, draw, frames=range(0, T, 2), blit=False)
        ani.save(out / f"{name}.mp4", writer=animation.FFMpegWriter(fps=15, bitrate=1800), dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp4_yaw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clips", nargs="+", default=["F1", "F2", "F3", "F4", "F5"])
    ap.add_argument("--pred_csv", default=None, help="기본: results/{name}/seed{seed}/test_pred.csv")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--mode", default="replay", choices=["replay", "queue", "after"],
                    help="replay = 라벨 시간선 → 가상 경로 → 2 m 뒤에서 따라감 / queue = 큐 항목을 자리 기준으로 실행 / after = 사람이 다 걸은 뒤 출발점에서 라벨 시간선을 재생 (사후 재생, 2 m 제약 없음)")
    a = ap.parse_args()
    clips = load_frames()
    v_go, w_turn = train_medians(clips)
    print(f"학습 영상에서 잰 값: 직진 속도 중앙값 {v_go:.2f} m/s, 회전 각속도 중앙값 {w_turn:.0f} deg/s")
    df = pd.read_csv(a.pred_csv or RESULTS_DIR / a.name / f"seed{a.seed}" / "test_pred.csv")
    out = RESULTS_DIR / "follow" / a.mode
    for n in a.clips:
        c = clips[n]
        T = len(c["label"])
        truth = np.array([CLASSES[v] if v >= 0 else "-" for v in c["label"]], dtype=object)
        pred = np.array(["-"] * T, dtype=object)
        conf = np.zeros(T)
        g = df[df["clip"] == n]
        pred[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
        conf[g["end_frame"].to_numpy()] = g["conf"].to_numpy()
        X, Z, R, CMD, items = {"replay": simulate_replay, "queue": simulate, "after": simulate_after}[a.mode](c, pred, conf, v_go, w_turn)
        pd.DataFrame([dict(time_s=round(it["t"] / FPS, 2), label=it["lab"], person_path_m=round(it["s"], 2)) for it in items]) \
            .to_csv(out.mkdir(parents=True, exist_ok=True) or out / f"queue_{n}.csv", index=False)
        render(n, truth, pred, conf, X, Z, R, CMD, items, out, video=not a.no_video)
        msg = f"{n}: 큐 {' → '.join(it['lab'] for it in items)}  |  끝 위치 사람 ({X[-1]:+.1f}, {Z[-1]:.1f}) 로봇 ({R[-1, 0]:+.1f}, {R[-1, 1]:.1f})"
        if a.mode == "after":   # 라벨로 다시 그린 경로 vs 실제 경로
            yaw = np.degrees(np.unwrap(np.radians(c["yaw"])))
            msg += (f"  |  끝점 오차 {np.hypot(X[-1] - R[-1, 0], Z[-1] - R[-1, 1]):.2f} m, "
                    f"몸통 방향 변화 사람 {yaw[-15:].mean() - yaw[:15].mean():+.0f}° / 로봇 {-np.degrees(R[-1, 2]):+.0f}° (+ = 왼쪽)")
        print(msg)


if __name__ == "__main__":
    main()
