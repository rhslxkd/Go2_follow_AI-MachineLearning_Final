# 3D 렌더링 (MuJoCo): 분류기 라벨 큐대로 움직이는 Go2 + 사람 뼈대
#   과제 레포 viz_mujoco_follow.py 를 바탕으로, follow()(사람 위치를 보고 따라감)를 라벨 큐 실행(p4_follow_sim.simulate)으로 바꿨다
#   MuJoCo 는 렌더링 전용: 보행은 정해진 박자의 트롯 동작이고, 몸통의 이동만 라벨이 결정한다 (실제 보행 제어 아님)
#   사용: python scripts/p7_mujoco_follow.py --clips F2 F3 F5        (첫 실행 때 공개 Go2 모델을 내려받는다)
#   출력: results/videos/{clip}_label_follow.mp4
import argparse
import os
import sys
from pathlib import Path

import cv2
import imageio
import mujoco
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, load_frames
from p4_follow_sim import simulate, simulate_replay, simulate_after, train_medians, FPS

ROOT = Path(__file__).resolve().parent.parent
START_LINE = 1.0      # p1_3 가 뺀 값: 궤적 z + 1 = 카메라 거리
HEAD = 0.29           # Go2 몸통 중심 → 머리 (m). 시작할 때 머리를 카메라 자리에 둔다
BASE_Z = 0.27
CADENCE = 2.0
LEGS = {"FL": 0.0, "RR": 0.0, "FR": np.pi, "RL": np.pi}
BONES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
         (11, 12), (11, 23), (12, 24), (23, 24),
         (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
         (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
         (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]
ORANGE, WHITE = np.array([1.0, 0.55, 0.1, 1.0], np.float32), np.array([0.95, 0.95, 0.95, 1.0], np.float32)
BGR = {"stop": (158, 158, 158), "go": (168, 120, 76), "left": (75, 162, 84), "right": (86, 87, 228), "back": (162, 121, 178)}
W, H, PANEL = 640, 480, 300


def sphere(scn, pos, radius, rgba):
    g = scn.geoms[scn.ngeom]; scn.ngeom += 1
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(pos, float), np.eye(3).flatten(), rgba)


def capsule(scn, p1, p2, radius, rgba):
    g = scn.geoms[scn.ngeom]; scn.ngeom += 1
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    if hasattr(mujoco, "mjv_connector"):
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, p1, p2)
    else:
        mujoco.mjv_makeConnector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, *p1, *p2)


def draw_human(scn, P):
    for i, j in BONES:
        capsule(scn, P[i], P[j], 0.012 if i <= 10 else 0.025, ORANGE)
    for i in range(33):
        sphere(scn, P[i], 0.018 if i <= 10 else 0.035, WHITE)
    capsule(scn, (P[11] + P[12]) / 2, (P[9] + P[10]) / 2, 0.012, ORANGE)


def panel(k, truth, pred, conf, cmd, items):
    img = np.full((H, PANEL, 3), 255, np.uint8)
    def put(s, y, c=(30, 30, 30), sc=0.55, th=1, x=12):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)
    put(f"t = {k / FPS:5.2f} s", 30)
    for y, lbl, v, extra in [(70, "truth", truth, ""), (105, "pred", pred, f" {conf:.2f}" if pred in BGR else ""), (140, "Go2", cmd, "")]:
        put(lbl, y)
        if v in BGR:
            cv2.rectangle(img, (80, y - 20), (190, y + 7), BGR[v], -1)
            put(v, y, (255, 255, 255), 0.6, 2, x=88)
            put(extra, y, x=196)
        else:
            put(v, y, x=88)
    put("queue (label @ path m):", 185)
    shown = [it for it in items if it["t"] <= k][-9:]
    for j, it in enumerate(shown):
        put(f"{it['t'] / FPS:5.1f}s  {it['lab']:5s} @ {it['s']:.1f} m", 215 + 26 * j, BGR.get(it["lab"], (30, 30, 30)))
    put("Go2 moves on labels only,", H - 40, (90, 90, 90), 0.45)
    put("not on the person's position", H - 20, (90, 90, 90), 0.45)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp8_h0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clips", nargs="+", default=["F2", "F3", "F5"])
    ap.add_argument("--mode", default="after", choices=["after", "replay", "queue"],
                    help="after = 사람이 다 걸은 뒤 라벨 시간선 재생 / replay = 2 m 뒤 가상 경로 추종 / queue = 큐 자리 실행")
    a = ap.parse_args()
    from robot_descriptions import go2_mj_description
    model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml"))
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data = mujoco.MjData(model)
    adr = {leg: [model.joint(f"{leg}_{part}_joint").qposadr[0] for part in ("hip", "thigh", "calf")] for leg in LEGS}
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    clips = load_frames()
    v_go, w_turn = train_medians(clips)
    df = pd.read_csv(ROOT / "results" / a.name / f"seed{a.seed}" / "test_pred.csv")
    os.makedirs(ROOT / "results" / "videos", exist_ok=True)
    for n in a.clips:
        c = clips[n]
        T = len(c["label"])
        truth = np.array([CLASSES[v] if v >= 0 else "-" for v in c["label"]], dtype=object)
        pred = np.array(["-"] * T, dtype=object)
        conf = np.zeros(T)
        g = df[df["clip"] == n]
        pred[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
        conf[g["end_frame"].to_numpy()] = g["conf"].to_numpy()
        _, _, R, CMD, items = {"after": simulate_after, "replay": simulate_replay, "queue": simulate}[a.mode](c, pred, conf, v_go, w_turn)

        traj = np.load(ROOT / "data" / "processed" / f"{n}_traj.npy")               # (T, 33, 3)
        human = np.stack([START_LINE + traj[..., 2], -traj[..., 0], traj[..., 1]], -1)   # MuJoCo [앞, 왼쪽, 위], 원점 = 카메라
        # 시뮬레이션 좌표 (x 오른쪽, z 앞, th 오른쪽 회전 +) → MuJoCo (앞, 왼쪽, yaw 왼쪽 회전 +). 시뮬 위치 = Go2 머리
        head = np.stack([R[:, 1], -R[:, 0]], 1)
        yaw = -R[:, 2]
        body = head - HEAD * np.stack([np.cos(yaw), np.sin(yaw)], 1)
        speed = np.r_[0, np.linalg.norm(np.diff(body, axis=0), axis=1) * FPS]
        out = ROOT / "results" / "videos" / f"{n}_label_{a.mode}.mp4"
        writer = imageio.get_writer(out, fps=int(round(FPS)), macro_block_size=1)
        phase = 0.0
        for k in range(len(R)):
            kk = min(k, T - 1)                                 # 영상이 끝난 뒤에는 사람을 마지막 자세로 둔다
            stride = min(speed[k] / 0.3, 1.0)
            phase += 2 * np.pi * CADENCE / FPS * (stride > 0.05)
            data.qpos[:3] = [body[k, 0], body[k, 1], BASE_Z]
            data.qpos[3:7] = [np.cos(yaw[k] / 2), 0, 0, np.sin(yaw[k] / 2)]
            for leg, off in LEGS.items():
                p = phase + off
                data.qpos[adr[leg]] = [0.0, 0.9 - 0.25 * stride * np.sin(p), -1.8 - 0.35 * stride * max(0.0, np.cos(p))]
            mujoco.mj_forward(model, data)
            hip = human[kk, [23, 24]].mean(0)
            cam.lookat[:] = [(body[k, 0] + hip[0]) / 2, (body[k, 1] + hip[1]) / 2, 0.5]
            cam.distance, cam.azimuth, cam.elevation = 4.5, 150.0, -22.0
            renderer.update_scene(data, cam)
            draw_human(renderer.scene, human[kk])
            frame = renderer.render()
            if a.mode == "after" and k >= T:
                side = panel(k - T, truth[k - T], pred[k - T] if k - T < T else "-", conf[min(k - T, T - 1)], CMD[k], items) if k - T < T \
                    else panel(T, "(replay end)", "-", 0, CMD[k], items)
                cv2.putText(side, "REPLAY of label timeline", (12, H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
            else:
                side = panel(k, truth[kk] if k < T else "(video ended)", pred[kk] if k < T else "-", conf[kk] if k < T else 0,
                             CMD[k], items)
            writer.append_data(np.concatenate([frame, cv2.cvtColor(side, cv2.COLOR_BGR2RGB)], 1))
        writer.close()
        print(f"saved {out}  ({len(R) / FPS:.1f} s)  큐: {' → '.join(it['lab'] for it in items)}")


if __name__ == "__main__":
    main()
