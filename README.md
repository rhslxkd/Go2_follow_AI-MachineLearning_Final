# Go2 동행: 사람과 동행하는 4족 로봇을 위한 보행 동작 분류

AI & Machine Learning 2분반 Final Project · 20220469 장현수

35 cm 높이의 고정 카메라로 앞서 걷는 사람을 찍고, 지난 1초(30프레임)의 관절 움직임으로 현재 동작을
5개 클래스(`stop`, `go`, `left`, `right`, `back`) 중 하나로 분류한다.
예측 라벨은 큐에 쌓이고, 가상의 Go2가 그 라벨만으로 사람을 따라간다.

## 1. 설치 (Python 3.9)

conda(Miniconda)로 Python 3.9 환경을 만들고 패키지를 설치한다. 윈도우는 Anaconda Prompt에서 실행한다.

```bash
conda create -n ai_ml python=3.9 -y
conda activate ai_ml
pip install -r requirements.txt
```

아래 명령은 모두 이 환경에서, 레포 폴더(README가 있는 곳)에서 실행한다.

## 2. 학습

원본 영상은 레포에 없다. `data/raw_keypoints/`(MediaPipe 관절)에서 시작한다.

```bash
# 전처리 (1~2분)
python scripts/p1_2_post_processing.py   # 높이 보정 (끝나면 Viser 뷰어가 뜬다. Ctrl+C 로 종료)
python scripts/p1_3_trajectory.py        # 위치 복원
python scripts/p1_4_smoothing.py         # 스무딩 (실험 7 의 입력)
python scripts/p1_9_new_clips.py         # 테스트 G·P·H·X 전처리 (P 는 전용 거리 환산값)
python scripts/p1_8_merge_manual.py      # 수동 라벨 합치기 → clips_manual.csv
python scripts/p2_create_dataset.py      # 데이터셋

# 최종 모델(실험 4, MLP) 학습과 채점 (몇 분). --model 의 기본값이 mlp
python scripts/p3_train.py --name exp4_yaw --input traj --stride 5 --yaw
python scripts/p3_eval.py --name exp4_yaw --places G P H X    # 학습에 없던 장소·사람
python scripts/p5_events.py exp4_yaw --split val              # 회전 사건 지표
python scripts/p5_failures.py                                 # 실패 분석 → results_manual/failures.md
```

실험 0~8 전체를 다시 돌리려면 (맥 CPU에서 약 1.5~2시간, bash 필요. 윈도우는 Git Bash):

```bash
bash scripts/run_all.sh manual           # p1_8 → p2 → p3 (실험 0~8) → p5 → p6
```

학습된 모델(`checkpoints_manual/`)이 레포에 있으므로 `p3_train.py` 를 건너뛰고 채점만 해도 된다.
시드는 고정했지만 운영체제에 따라 학습 결과의 소수 셋째 자리가 달라질 수 있다.

## 3. 데모

```bash
python scripts/p4_follow_sim.py --mode after   # 2D 경로 (results_manual/follow/after/)
python scripts/p7_mujoco_follow.py             # 3D MuJoCo (results_manual/videos/)
python scripts/p8_demo.py                      # 데모 영상 (원본 영상 필요: 5번의 드라이브 링크)
```

MuJoCo는 렌더링에만 쓴다. 보행은 정해진 트롯 동작이고, 몸통의 이동만 라벨이 결정한다.

## 4. 결과

검증 = A~E 장소 하나 빼기 5겹, 시드 3개 평균 ± 표준편차. 테스트는 학습에 쓰지 않은 장소다.

| | 검증 (5겹) | 테스트 F |
|---|---|---|
| 실험 0 베이스라인 | 0.607 ± 0.011 | 0.681 ± 0.061 |
| 실험 4 최종 (MLP + traj + 간격 5 + yaw) | 0.690 ± 0.008 | 0.817 ± 0.013 |
| 실험 4 회전 사건: 감지 · 시점 · 가짜 | 73% · +0.33초 · 2.5/분 | 100% · +0.08초 · 1.8/분 |

| 추가 테스트 (실험 4, 재학습 없음) | macro-F1 |
|---|---|
| G: 같은 사람, 새 장소(어두움) | 0.752 ± 0.049 |
| H: 같은 사람, 약점을 겨냥한 대본 | 0.745 ± 0.018 |
| P: 다른 사람 | 0.656 ± 0.007 |
| X: 대본 없는 자유 경로 (X3·X4) | 0.369 ± 0.010 |

실험 전체 표는 `results_manual/experiments.md`, 실패 분석은 `results_manual/failures.md`.

## 5. 폴더

| 경로 | 내용 |
|---|---|
| `data/raw_keypoints/` | MediaPipe 관절 (3D world + 2D 화면). 재실행의 시작점 |
| `data/labels/clips_manual.csv` | 수동 라벨 331구간, 영상 47개 (최종 정답) |
| `scripts/p1_*` ~ `p8_*` | 전처리, 데이터셋, 학습, 채점, 사건 지표, 그림, 시뮬레이션, 데모 |
| `scripts/label_tool.py` | 프레임 단위 수동 라벨 도구 |
| `checkpoints_manual/` | 실험별 학습된 모델 (시드 0, 1, 2) |
| `results_manual/` | 실험별 요약(summary.json), 혼동 행렬, 그림, experiments.md, failures.md |

원본 영상은 레포에 올리지 않는다(`.gitignore`). 테스트 F의 5개(F1~F5)와 데모의 실패 장면에 쓰는 X3는 [Google Drive](https://drive.google.com/drive/folders/1iLfeiGnYCsaFj-7Ln0PqSISAidFq__Cb)에서 받을 수 있다.

- 받은 `.MOV` 파일을 `data/raw_videos/`에 넣으면 `python scripts/p8_demo.py`로 데모 영상을 다시 만들 수 있다.
- 관절을 영상에서 다시 뽑으려면 `data/raw_keypoints/`의 해당 `.npz`를 지우고 `python scripts/p1_create_raw_keypoints.py`를 실행한다.
- 나머지 영상은 공개하지 않고 관절만 올린다. 다른 사람(P)은 동의를 받아 관절만 공개한다.

## 6. 재현을 위해 고정한 것

- 시드 0, 1, 2를 고정하고 평균 ± 표준편차로 보고한다.
- 라벨 세트(`LABEL_SET`)와 학습 장소(`TRAIN_PLACES`)는 환경 변수이고, 기본값이 보고서의 설정이다.
- 테스트 장소가 학습에 섞이면 코드가 중단된다.
