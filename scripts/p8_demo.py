# 데모 영상 (MuJoCo 렌더링). 장면 3개를 mp4 하나로 만든다
#   장면마다: 실제 영상 → Go2 시점의 3D 화면 (사람이 걷는 동안 라벨이 큐에 쌓임) → 카메라가 밖으로 돈다 → Go2 가 큐를 처음부터 실행
#   장면 1 go·stop (F1) / 2 left (F2) / 3 right (F3) / 4 back (F5) / 5 실패 (X3 앞 20초)
#   같은 오답이 0.3초 넘게 이어지면 화면에 '틀림: 정답 → 예측' 자막이 뜬다
#   렌더링 전용: 보행은 정해진 트롯 동작, 몸통의 이동만 라벨이 결정한다. Go2 는 사람 위치를 보지 않는다
#   흰 선 = 사람이 간 길, 주황 선 = Go2 가 라벨만으로 간 길
#   사용: python scripts/p8_demo.py                                      → results/videos/demo.mp4
#         python scripts/p8_demo.py --every 15 --out demo_preview.mp4    (15프레임마다 한 장, 빠른 확인)
#         python scripts/p8_demo.py --scenes 5
#   필요: data/raw_videos/ 의 원본 영상, p3_eval.py --places X 의 예측
import argparse
import os
import sys
from pathlib import Path

import cv2
import imageio
import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import CLASSES, RESULTS_DIR, load_frames
from p4_follow_sim import simulate_after, train_medians, FPS, COL
from p7_mujoco_follow import sphere, capsule, BONES, LEGS, HEAD, BASE_Z, CADENCE, START_LINE

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720
F_PX = 990.5                 # 초점거리(px). p1_3 에서 보정한 값 (h_35_wide 3 m 정지). 세로 1920 px 영상 기준
RAW_H = 1920
FOVY_CAM = float(np.degrees(2 * np.arctan(RAW_H / 2 / F_PX)))   # 실제 카메라의 세로 화각 (약 88도)
FOVY_VIEW = 45.0             # 밖에서 볼 때의 화각
RGB = {k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) for k, v in COL.items() if k != "-"}
KO = {"stop": "stop", "go": "go", "left": "left", "right": "right", "back": "back", "wait": "대기"}   # 화면 표기. 라벨은 보고서와 같은 영어 이름
GRAY, ORANGE = np.array([0.85, 0.85, 0.85, 1.0], np.float32), np.array([1.0, 0.55, 0.1, 1.0], np.float32)
X3_CUT = 622                 # 실패 장면은 X3 의 앞 20.7초만 쓴다 (전체 32초를 다 넣으면 영상이 3분을 넘는다)
FONTS = ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
         "C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]
_font_cache = {}


WHERE = {"F": "학습에 쓰지 않은 장소", "X": "대본 없이 자유롭게 걸은 영상 (앞 20초)"}
SCENES = [   # (영상, 자를 프레임 수, 장면 제목, 제목 화면의 '볼 것')
    ("F1", None, "go · stop", "걷기 시작하면 예측이 go 로, 멈추면 stop 으로 바뀐다"),
    ("F2", None, "left", "왼쪽으로 꺾을 때 예측이 left 로 바뀐다"),
    ("F3", None, "right", "회전이 끝난 뒤에도 right 예측이 이어져 Go2 가 사람보다 더 돈다"),
    ("F5", None, "back", "사람이 돌아서 다가오면 예측이 back 으로 바뀌고 Go2 가 물러난다"),
    ("X3", X3_CUT, "실패", "멈췄다가 도는 회전과 돌아오는 동작을 다른 동작으로 본다"),
]


def font(size):
    if size not in _font_cache:
        path = next((p for p in FONTS if os.path.exists(p)), None)
        assert path, "한글 글꼴을 찾지 못함 → FONTS 에 글꼴 경로를 추가"
        _font_cache[size] = ImageFont.truetype(path, size)
    return _font_cache[size]


def smoothstep(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


# ---------------- 3D 장면 ----------------
class World:
    def __init__(self):
        from robot_descriptions import go2_mj_description
        self.model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml"))
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = W, H
        self.data = mujoco.MjData(self.model)
        self.adr = {leg: [self.model.joint(f"{leg}_{p}_joint").qposadr[0] for p in ("hip", "thigh", "calf")] for leg in LEGS}
        self.renderer = mujoco.Renderer(self.model, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.phase = 0.0

    def set_robot(self, body, yaw, speed, hidden=False):
        """몸통 위치·방향을 그대로 놓고(물리 계산 없음), 다리는 속도에 맞춘 트롯 동작"""
        stride = min(speed / 0.3, 1.0)
        self.phase += 2 * np.pi * CADENCE / FPS * (stride > 0.05)
        self.data.qpos[:3] = [body[0], body[1], -5.0 if hidden else BASE_Z]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for leg, off in LEGS.items():
            p = self.phase + off
            self.data.qpos[self.adr[leg]] = [0.0, 0.9 - 0.25 * stride * np.sin(p), -1.8 - 0.35 * stride * max(0.0, np.cos(p))]

    def render(self, pose, fovy, human=None, trails=(), alpha=1.0):
        """pose = (lookat, distance, azimuth, elevation). trails = [(바닥 위 점들 (N, 2), 색)]. alpha < 1 이면 사람을 반투명하게"""
        mujoco.mj_forward(self.model, self.data)
        self.model.vis.global_.fovy = fovy
        self.cam.lookat[:] = pose[0]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = pose[1], pose[2], pose[3]
        self.renderer.update_scene(self.data, self.cam)
        scn = self.renderer.scene
        for pts, rgba in trails:
            for a, b in zip(pts[:-1], pts[1:]):
                if np.hypot(*(b - a)) > 0.01:
                    capsule(scn, [a[0], a[1], 0.012], [b[0], b[1], 0.012], 0.012, rgba)
        if human is not None:          # 사람 뼈대 (p7 의 draw_human 과 같은 모양, 투명도만 추가)
            bone, joint = np.array([1.0, 0.55, 0.1, alpha], np.float32), np.array([0.95, 0.95, 0.95, alpha], np.float32)
            for i, j in BONES:
                capsule(scn, human[i], human[j], 0.012 if i <= 10 else 0.025, bone)
            for i in range(33):
                sphere(scn, human[i], 0.018 if i <= 10 else 0.035, joint)
            capsule(scn, (human[11] + human[12]) / 2, (human[9] + human[10]) / 2, 0.012, bone)
        return self.renderer.render()


def fpv_pose(h, pitch_deg):
    """Go2 눈높이 카메라: 원점, 높이 h, 정면에서 pitch 만큼 위를 본다"""
    e = np.radians(pitch_deg)
    d = 0.5
    return (np.array([d * np.cos(e), 0.0, h + d * np.sin(e)]), d, 0.0, pitch_deg)


def chase_pose(body, hip, look=None):
    """밖에서 보는 카메라: Go2 와 사람의 가운데를 본다. 둘이 멀어지면 물러난다"""
    target = np.array([(body[0] + hip[0]) / 2, (body[1] + hip[1]) / 2, 0.5])
    look = target if look is None else 0.92 * look + 0.08 * target
    sep = float(np.hypot(hip[0] - body[0], hip[1] - body[1]))
    return (look, max(4.0, 3.0 + 0.9 * sep), 70.0, -24.0)     # 오른쪽 뒤에서 비스듬히: Go2 가 앞쪽, 사람이 뒤쪽에 보인다


def cam_position(pose):
    a, e = np.radians(pose[2]), np.radians(pose[3])
    return pose[0] - pose[1] * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def lerp_pose(p0, p1, u):
    return (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u, p0[2] + (p1[2] - p0[2]) * u, p0[3] + (p1[3] - p0[3]) * u)


# ---------------- 자료 ----------------
def load_clip(clips, name, a, cut=None):
    """한 영상의 정답·예측·확신도, MuJoCo 좌표의 사람 관절. cut 을 주면 앞에서 그 프레임 수만 쓴다"""
    c = clips[name]
    T = len(c["label"])
    sub = "" if name[0] == "F" else f"eval_{name[0]}"
    df = pd.read_csv(RESULTS_DIR / a.name / sub / f"seed{a.seed}" / "test_pred.csv")
    truth = np.array([CLASSES[v] if v >= 0 else "-" for v in c["label"]], dtype=object)
    pred, conf = np.array(["-"] * T, dtype=object), np.zeros(T)
    g = df[df["clip"] == name]
    assert len(g), f"{name} 의 예측이 없음"
    pred[g["end_frame"].to_numpy()] = g["pred"].to_numpy()
    conf[g["end_frame"].to_numpy()] = g["conf"].to_numpy()
    traj = np.load(ROOT / "data" / "processed" / f"{name}_traj.npy")                 # (T, 33, 3) 오른쪽, 위, 앞
    human = np.stack([START_LINE + traj[..., 2], -traj[..., 0], traj[..., 1]], -1)   # MuJoCo [앞, 왼쪽, 위], 원점 = 카메라
    if cut:
        c, T = {k: v[:cut] for k, v in c.items()}, cut
        truth, pred, conf, traj, human = truth[:cut], pred[:cut], conf[:cut], traj[:cut], human[:cut]
    return dict(name=name, c=c, T=T, truth=truth, pred=pred, conf=conf, traj=traj, human=human)


def robot_track(R):
    """시뮬레이션 상태 (x 오른쪽, z 앞, th 오른쪽 회전 +) → MuJoCo 의 몸통 위치, 방향, 속도. 시뮬 위치 = Go2 머리"""
    head = np.stack([R[:, 1], -R[:, 0]], 1)
    yaw = -R[:, 2]
    body = head - HEAD * np.stack([np.cos(yaw), np.sin(yaw)], 1)
    speed = np.r_[0, np.linalg.norm(np.diff(body, axis=0), axis=1) * FPS]
    return body, yaw, speed


def fit_camera(name, traj):
    """실제 카메라의 높이와 기울기: 복원한 3D 관절을 화면에 비췄을 때 MediaPipe 의 2D 관절과 가장 잘 겹치는 값 (격자 탐색)"""
    z = np.load(ROOT / "data" / "raw_keypoints" / f"{name}.npz", allow_pickle=True)
    Wr, Hr = int(z["width"]), int(z["height"])
    idx = [0, 11, 12, 23, 24, 25, 26, 27, 28]
    uv = (z["uv"] * np.array([Wr, Hr])).reshape(-1, 33, 2)[:len(traj), idx]
    X, Y, Zc = traj[:, idx, 0], traj[:, idx, 1], traj[:, idx, 2] + START_LINE
    best = (1e9, 0.3, 0.0)
    for h in np.linspace(0.05, 0.60, 56):
        for p in np.radians(np.linspace(-10, 15, 101)):
            yc = np.cos(p) * (Y - h) - np.sin(p) * Zc
            zr = np.sin(p) * (Y - h) + np.cos(p) * Zc
            err = np.abs(np.stack([Wr / 2 + F_PX * X / zr, Hr / 2 - F_PX * yc / zr], -1) - uv).mean() / Hr
            if err < best[0]:
                best = (err, h, float(np.degrees(p)))
    return best


def video_frames(name):
    """원본 영상의 프레임 (p1 과 같은 방식으로 세워서)"""
    cap = cv2.VideoCapture(str(ROOT / "data" / "raw_videos" / f"{name}.MOV"))
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if rot == 90:
            f = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
        yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def video_canvas(f):
    """세로 영상을 가로 화면 가운데에 놓고, 양옆은 같은 프레임을 흐리게 채운다"""
    w = int(round(f.shape[1] * H / f.shape[0]))
    bg = cv2.GaussianBlur(cv2.resize(f, (W, int(round(f.shape[0] * W / f.shape[1])))), (0, 0), 25)
    y0 = (bg.shape[0] - H) // 2
    out = (bg[y0:y0 + H] * 0.35).astype(np.uint8)
    x0 = (W - w) // 2
    out[:, x0:x0 + w] = cv2.resize(f, (w, H))
    return out


# ---------------- 화면 위 글자 ----------------
def chip(d, x, y, lab, wrong=False):
    if lab in RGB:
        d.rounded_rectangle((x, y, x + 104, y + 30), 6, fill=RGB[lab] + (255,), outline=(255, 60, 60, 255) if wrong else None, width=3)
        d.text((x + 52, y + 15), KO[lab], font=font(19), fill=(255, 255, 255, 255), anchor="mm")
    else:
        d.text((x + 4, y + 15), KO.get(lab, lab), font=font(19), fill=(230, 230, 230, 255), anchor="lm")


def hud(frame, t, clip, truth, pred, conf, cmd, items, title, sub, note="", miss=""):
    """정답·예측·확신도·Go2 명령(왼쪽 위), 큐(오른쪽 위), 장면 설명(아래)"""
    img = Image.fromarray(frame).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle((20, 18, 372, 196), 10, fill=(0, 0, 0, 150))
    d.text((36, 30), f"{clip}   {t:5.2f} 초", font=font(19), fill=(255, 255, 255, 255))
    wrong = truth in RGB and pred in RGB and truth != pred
    for y, lbl, v in [(66, "정답", truth), (106, "예측", pred), (146, "Go2", cmd)]:
        d.text((36, y + 15), lbl, font=font(19), fill=(210, 210, 210, 255), anchor="lm")
        chip(d, 96, y, v, wrong and lbl == "예측")
    if pred in RGB:
        d.text((212, 121), f"{conf:.2f}", font=font(19), fill=(255, 255, 255, 255), anchor="lm")
    if wrong:
        d.text((272, 121), "오답", font=font(19), fill=(255, 90, 90, 255), anchor="lm")
    if miss:
        d.rounded_rectangle((20, 204, 372, 246), 10, fill=(176, 40, 40, 215))
        d.text((36, 225), miss, font=font(19), fill=(255, 255, 255, 255), anchor="lm")
    shown = items[-7:]
    d.rounded_rectangle((W - 268, 18, W - 20, 62 + 28 * max(len(shown), 1)), 10, fill=(0, 0, 0, 150))
    d.text((W - 252, 30), "큐 (시각, 라벨)", font=font(18), fill=(210, 210, 210, 255))
    for j, it in enumerate(shown):
        d.text((W - 252, 60 + 28 * j), f"{it['t'] / FPS:5.1f}초  {KO[it['lab']]}", font=font(19),
               fill=RGB[it["lab"]] + (255,) if j < len(shown) - 1 else (255, 255, 255, 255))
    d.rectangle((0, H - 86, W, H), fill=(0, 0, 0, 150))
    d.text((28, H - 74), title, font=font(26), fill=(255, 255, 255, 255))
    d.text((28, H - 36), sub, font=font(18), fill=(215, 215, 215, 255))
    if note:
        d.text((W - 28, H - 36), note, font=font(18), fill=(255, 200, 90, 255), anchor="ra")
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"))


def wrong_runs(truth, pred, n=10):
    """프레임마다 오답 자막. 같은 오답(정답 → 예측)이 n 프레임 이상 이어진 곳에만 단다 (경계의 한두 프레임은 뺀다)"""
    key = [(t, p) if t in RGB and p in RGB and t != p else None for t, p in zip(truth, pred)]
    out, a = [""] * len(key), 0
    for i in range(1, len(key) + 1):
        if i == len(key) or key[i] != key[a]:
            if key[a] and i - a >= n:
                out[a:i] = [f"틀림: 정답 {KO[key[a][0]]} → 예측 {KO[key[a][1]]}"] * (i - a)
            a = i
    return out


def card(title, lines, seconds=2.2):
    img = Image.new("RGB", (W, H), (16, 20, 28))
    d = ImageDraw.Draw(img)
    d.text((W / 2, H / 2 - 40), title, font=font(46), fill=(255, 255, 255), anchor="mm")
    for j, s in enumerate(lines):
        d.text((W / 2, H / 2 + 34 + 40 * j), s, font=font(26), fill=(190, 198, 210), anchor="mm")
    return [np.asarray(img)] * int(seconds * FPS)


class Out:
    """프레임을 쓴다. every > 1 이면 그만큼 건너뛴다 (빠른 확인용. 건너뛰는 프레임은 그리지도 않는다)"""
    def __init__(self, path, every):
        self.w = imageio.get_writer(path, fps=int(round(FPS)), macro_block_size=1, quality=8)
        self.every, self.i = every, 0

    def want(self):
        self.i += 1
        return self.i % self.every == 0

    def add(self, frame):
        self.w.append_data(frame)


# ---------------- 장면 ----------------
def scene_after(world, out, D, v_go, w_turn, title):
    """실제 영상 → Go2 눈높이의 3D 화면 → 카메라가 돌아 나옴 → Go2 가 라벨 시간선을 처음부터 실행"""
    T, human = D["T"], D["human"]
    miss = wrong_runs(D["truth"], D["pred"])
    X, Z, R, CMD, items = simulate_after(D["c"], D["pred"], D["conf"], v_go, w_turn)
    R = R.copy()
    R[T:, 0] -= X[0]          # p4 는 사람의 출발점에서 재생한다. 여기서는 Go2 가 서 있던 자리(카메라)에서 재생한다
    R[T:, 1] -= Z[0]          # → 길 모양은 같고, 사람보다 출발 간격(약 2 m)만큼 뒤에서 끝난다
    body, yaw, speed = robot_track(R)
    err, h, pitch = fit_camera(D["name"], D["traj"])
    print(f"{D['name']}: 카메라 높이 {h:.2f} m, 기울기 {pitch:+.1f}도 (2D 관절과의 평균 차이 = 화면 높이의 {err:.1%})")
    eye = fpv_pose(h, pitch)
    person = np.stack([Z, -X], 1)                  # 바닥 위 사람 위치 (p4 와 같은 0.5초 평균)
    f0, f1 = int(2.0 * FPS), int(3.5 * FPS)        # 이 사이에서 실제 영상 → 3D 화면
    frames = video_frames(D["name"])
    for k in range(T):                              # 1) 사람이 걷는다. Go2 는 기다린다 (화면 = Go2 의 눈)
        vid = next(frames, None) if k <= f1 else None
        world.set_robot(body[k], yaw[k], 0.0, hidden=True)
        if not out.want():
            continue
        u = smoothstep((k - f0) / (f1 - f0))
        img = world.render(eye, FOVY_CAM, human[k]) if u > 0 else None
        if u < 1 and vid is not None:
            v = video_canvas(vid)
            img = v if img is None else cv2.addWeighted(v, 1 - u, img, u, 0)
        sub = "실제 촬영 영상 (카메라 = Go2 의 눈높이)" if u < 0.5 else "같은 시점의 3D 화면: 영상에서 뽑은 관절 33개"
        out.add(hud(img, k / FPS, D["name"], D["truth"][k], D["pred"][k], D["conf"][k], "wait",
                    [it for it in items if it["t"] <= k], title, sub, miss=miss[k]))
    look = None
    end = chase_pose(body[T], person[-1])
    n = int(3.0 * FPS)
    for j in range(n):                              # 2) 카메라가 Go2 의 눈에서 밖으로 돌아 나온다
        if not out.want():
            continue
        u = smoothstep(j / (n - 1))
        pose, fov = lerp_pose(eye, end, u), FOVY_CAM + (FOVY_VIEW - FOVY_CAM) * u
        # 카메라가 Go2 머리 안에서 출발하므로, 0.6~1.2 m 떨어지는 동안 Go2 를 서서히 나타낸다
        show = float(np.clip((np.linalg.norm(cam_position(pose) - cam_position(eye)) - 0.6) / 0.6, 0, 1))
        img = None
        if show < 1:
            world.set_robot(body[T], yaw[T], 0.0, hidden=True)
            img = world.render(pose, fov, human[-1], [(person[::3], GRAY)])
        if show > 0:
            world.set_robot(body[T], yaw[T], 0.0)
            vis = world.render(pose, fov, human[-1], [(person[::3], GRAY)])
            img = vis if img is None else cv2.addWeighted(img, 1 - show, vis, show, 0)
        out.add(hud(img, T / FPS, D["name"], D["truth"][-1], D["pred"][-1], D["conf"][-1], "wait", items, title,
                    "사람이 다 걸었다. 이제 Go2 가 쌓인 라벨을 처음부터 실행한다"))
    look = end[0]
    for k in range(T, len(R)):                      # 3) Go2 가 라벨 시간선을 재생한다. 사람은 마지막 자리에 서 있다
        world.set_robot(body[k], yaw[k], speed[k])
        pose = chase_pose(body[k], person[-1], look)
        look = pose[0]
        if not out.want():
            continue
        r = min(k - T, T - 1)
        img = world.render(pose, FOVY_VIEW, human[-1], [(person[::3], GRAY), (body[T:k + 1:3], ORANGE)], alpha=0.35)
        out.add(hud(img, r / FPS, D["name"], D["truth"][r], D["pred"][r], D["conf"][r], CMD[k],
                    [it for it in items if it["t"] <= r], title,
                    "Go2 는 사람 위치를 보지 않는다. 라벨(stop · go · left · right · back)만으로 움직인다", "라벨 시간선 재생 중", miss=miss[r]))
    print(f"{D['name']}: 큐 {' → '.join(it['lab'] for it in items)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="exp4_yaw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenes", nargs="+", type=int, default=list(range(1, len(SCENES) + 1)))
    ap.add_argument("--every", type=int, default=1, help="N 프레임마다 한 장만 그린다 (빠른 확인용)")
    ap.add_argument("--out", default="demo.mp4")
    a = ap.parse_args()
    clips = load_frames()
    v_go, w_turn = train_medians(clips)
    world = World()
    os.makedirs(RESULTS_DIR / "videos", exist_ok=True)
    path = RESULTS_DIR / "videos" / a.out
    out = Out(path, a.every)
    for i, (n, cut, what, see) in enumerate(SCENES, 1):
        if i not in a.scenes:
            continue
        lines = [f"{n}: {WHERE[n[0]]}", f"볼 것: {see}"] + (["사람이 걷는다 → 동작을 분류해 라벨을 쌓는다 → Go2 가 그 라벨대로 움직인다"] if i == 1 else [])
        for f in card(f"장면 {i} · {what}", lines)[::a.every]:
            out.add(f)
        scene_after(world, out, load_clip(clips, n, a, cut), v_go, w_turn, f"장면 {i} · {what} ({n})")
    out.w.close()
    print(f"saved {path}")


if __name__ == "__main__":
    main()
