# 수동 라벨(data/labels/manual/{영상}.csv, scripts/label_tool.py 로 작성)을 하나로 합쳐 clips_manual.csv 를 만든다
#   clips.csv 와 형식이 같다. 학습은 LABEL_SET=manual 로 이 파일을 쓴다 (scripts/p2_create_dataset.py)
#   라벨 기준: 회전·돌아섬 = 사람 눈으로 동작이 보이는 구간, 돌아섬 = 180° 돌기 시작 ~ 다가와 멈추기 직전,
#             등 돌림·대본 밖 동작·워치 조작 = 제외 (자동 라벨과 같은 규칙. 경계를 잡는 눈만 다름)
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
files = sorted((ROOT / "data" / "labels" / "manual").glob("*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
for clip, g in df.groupby("clip"):     # 영상마다 0 프레임부터 빈틈·겹침 없이 덮는지
    g = g.sort_values("start_frame")
    assert g.start_frame.iloc[0] == 0 and (g.start_frame.iloc[1:].values == g.end_frame.iloc[:-1].values + 1).all(), clip
out = ROOT / "data" / "labels" / "clips_manual.csv"
df.to_csv(out, index=False)
print(f"{len(files)}개 영상, {len(df)}개 구간 → {out.relative_to(ROOT)}")
print(df.assign(n=df.end_frame - df.start_frame + 1).groupby("class").n.sum().to_string())
