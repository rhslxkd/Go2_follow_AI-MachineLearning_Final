# Go2 동행: 사람과 동행하는 4족 로봇을 위한 보행 동작 분류

AI & Machine Learning 2분반 Final Project · 20220469 장현수

35 cm 높이의 고정 카메라로 앞서 걷는 사람을 찍고, 지난 1초(30프레임)의 관절 움직임으로 현재 동작을
5개 클래스(`stop`, `go`, `left`, `right`, `back`) 중 하나로 분류한다.
예측 라벨은 큐에 쌓이고, 가상의 Go2가 그 라벨만으로 사람을 따라간다.

## 빠른 실행 (최종 모델 하나만)

아래 순서대로 하면 최종 모델(실험 4)의 점수가 나온다. 관절과 라벨은 레포에 들어 있어 영상 없이 실행된다.

```bash
python -m venv .venv && source .venv/bin/activate   # 윈도우: .venv\Scripts\activate
pip install -r requirements.txt                     # Python 3.9
python scripts/p1_8_merge_manual.py                 # 수동 라벨 합치기
python scripts/p2_create_dataset.py                 # 데이터셋 만들기
python scripts/p3_train.py --name exp4_yaw --input traj --stride 5 --yaw   # 학습 + 검증 + 테스트 F
python scripts/p4_follow_sim.py --mode after        # 예측 라벨로 Go2 따라가기 (그림)
```

`p3_train.py`가 끝나면 검증 macro-F1 0.690 ± 0.008, 테스트 F 0.817 ± 0.013 근처가 출력되고, `results_manual/exp4_yaw/`에 혼동 행렬과 프레임별 예측 라벨이 저장된다. 아래 1~3번은 같은 과정을 단계별로 자세히 적은 것이다.

## 1. 설치 (Python 3.9)

conda(Miniconda)로 Python 3.9 환경을 만들고 패키지를 설치한다. 윈도우는 Anaconda Prompt에서 실행한다.

```bash
conda create -n ai_ml python=3.9 -y
conda activate ai_ml
python --version
pip install -r requirements.txt
```

`python --version`이 `Python 3.9.x`인지 확인한 뒤 설치한다. 다른 버전이면 numpy 등이 미리 빌드된 파일을 찾지 못해 설치가 실패한다.

아래 명령은 모두 이 환경에서, 레포 폴더(README가 있는 곳)에서 한 줄씩 실행한다.

## 2. 학습

원본 영상은 레포에 없다. `data/raw_keypoints/`(MediaPipe 관절)에서 시작한다.

**(선택) 원본 영상에서 관절 추출부터 다시 하기**

테스트 F의 5개(F1~F5)와 X3의 원본 영상을 [Google Drive](https://drive.google.com/drive/folders/1iLfeiGnYCsaFj-7Ln0PqSISAidFq__Cb)에 올려 두었다. 관절 추출을 직접 해 보려면 먼저 이 영상을 받아야 한다.

1. 드라이브에서 `.MOV` 6개를 받아 `data/raw_videos/`에 넣는다.
2. `data/raw_keypoints/`에서 `F1.npz`~`F5.npz`와 `X3.npz`를 지우거나 다른 폴더로 옮긴다. `.npz`가 이미 있는 영상은 건너뛰기 때문이다.
3. 아래를 실행한다. 영상 하나에 1분쯤 걸린다.

```bash
python scripts/p1_create_raw_keypoints.py
```

MediaPipe의 출력은 운영체제에 따라 조금 다르다. 윈도우에서 다시 뽑았을 때 프레임 수는 같았고, 화면 좌표는 관절에 따라 화면 크기의 최대 6%까지 달랐다. 보고서의 수치는 레포에 있는 관절 파일 기준이다.

**전처리** (1~2분)

```bash
python scripts/p1_2_post_processing.py
python scripts/p1_3_trajectory.py
python scripts/p1_4_smoothing.py
python scripts/p1_9_new_clips.py
python scripts/p1_8_merge_manual.py
python scripts/p2_create_dataset.py
```

| 스크립트 | 하는 일 |
|---|---|
| `p1_2_post_processing.py` | 높이 보정. 끝나면 Viser 뷰어가 뜬다. Ctrl+C로 종료하고 다음으로 간다 |
| `p1_3_trajectory.py` | 위치 복원 |
| `p1_4_smoothing.py` | 스무딩 (실험 7의 입력) |
| `p1_9_new_clips.py` | 테스트 G·P·H·X 전처리 (P는 전용 거리 환산값) |
| `p1_8_merge_manual.py` | 수동 라벨 합치기 → `clips_manual.csv` |
| `p2_create_dataset.py` | 데이터셋 |

**최종 모델(실험 4, MLP) 학습과 채점** (몇 분)

```bash
python scripts/p3_train.py --name exp4_yaw --input traj --stride 5 --yaw
python scripts/p3_eval.py --name exp4_yaw --places G P H X
python scripts/p5_events.py exp4_yaw --split val
python scripts/p5_failures.py
```

| 스크립트 | 하는 일 |
|---|---|
| `p3_train.py` | 5겹 검증과 테스트 F 채점. `--model`의 기본값이 mlp |
| `p3_eval.py` | 학습에 없던 장소·사람(G, P, H, X) 채점. 재학습 없음 |
| `p5_events.py` | 회전 사건 지표 |
| `p5_failures.py` | 실패 분석 수치 → `results_manual/failures.md` |

학습된 모델(`checkpoints_manual/`)이 레포에 있으므로 `p3_train.py`를 건너뛰고 채점만 해도 된다. 이때는 보고서와 같은 값이 나온다.
`p3_train.py`를 실행하면 모델과 `results_manual/exp4_yaw/`를 새로 덮어쓴다. 시드는 고정했지만 컴퓨터가 다르면 학습 결과가 0.01 안팎으로 달라지고, 그 모델로 만든 채점·실패 분석·데모도 조금 달라진다(4번의 재실행 표).

**실험 0~8 전체** (맥 CPU에서 약 1.5~2시간. bash가 필요하다. 윈도우는 Git Bash)

```bash
bash scripts/run_all.sh manual
```

## 3. 데모

`p8_demo.py`(데모 영상)는 원본 영상이 필요하다. 먼저 [Google Drive](https://drive.google.com/drive/folders/1iLfeiGnYCsaFj-7Ln0PqSISAidFq__Cb)에서 `.MOV` 6개(F1~F5, X3)를 받아 `data/raw_videos/`에 넣는다. `p4_follow_sim.py`와 `p7_mujoco_follow.py`는 영상 없이 실행된다.

```bash
python scripts/p4_follow_sim.py --mode after
python scripts/p7_mujoco_follow.py
python scripts/p8_demo.py
```

| 스크립트 | 결과 |
|---|---|
| `p4_follow_sim.py --mode after` | 2D 경로 (`results_manual/follow/after/`) |
| `p7_mujoco_follow.py` | 3D MuJoCo (`results_manual/videos/`) |
| `p8_demo.py` | 데모 영상 (`results_manual/videos/demo.mp4`). `data/raw_videos/`에 원본 영상이 있어야 한다 |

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

**다른 컴퓨터에서 처음부터 다시 실행한 결과**

zip으로 받은 레포를 윈도우(x86, Anaconda Prompt)에서 이 README의 1~3번 그대로 실행했다(2026-12-20). 설치, 전처리, 학습, 채점, 2D·MuJoCo 데모까지 모두 실행됐다.

| | 보고서 (맥) | 윈도우에서 재실행 |
|---|---|---|
| 검증 (5겹) | 0.690 ± 0.008 | 0.684 ± 0.005 |
| 테스트 F | 0.817 ± 0.013 | 0.810 ± 0.009 |
| G | 0.752 ± 0.049 | 0.755 ± 0.034 |
| H | 0.745 ± 0.018 | 0.746 ± 0.021 |
| P | 0.656 ± 0.007 | 0.650 ± 0.029 |
| X | 0.369 ± 0.010 | 0.370 ± 0.013 |
| 회전 사건 (검증): 감지 · 시점 · 가짜 | 73% · +0.33초 · 2.5/분 | 75% · +0.33초 · 2.4/분 |

데이터셋(프레임 수, 학습 창 2,039개)은 같게 만들어졌고, 점수 차이는 모두 시드 편차 안이다. X의 X3는 윈도우에서 영상으로부터 다시 뽑은 관절을 썼다.

## 5. 폴더

| 경로 | 내용 |
|---|---|
| `data/raw_keypoints/` | MediaPipe 관절 (3D world + 2D 화면). 재실행의 시작점 |
| `data/labels/clips_manual.csv` | 수동 라벨 331구간, 영상 47개 (최종 정답) |
| `scripts/p1_*` ~ `p8_*` | 전처리, 데이터셋, 학습, 채점, 사건 지표, 그림, 시뮬레이션, 데모 |
| `scripts/label_tool.py` | 프레임 단위 수동 라벨 도구 |
| `checkpoints_manual/` | 실험별 학습된 모델 (시드 0, 1, 2) |
| `results_manual/` | 실험별 요약(summary.json), 혼동 행렬, 그림, experiments.md, failures.md |

원본 영상은 레포에 올리지 않는다(`.gitignore`). 테스트 F의 5개와 데모의 실패 장면에 쓰는 X3만 드라이브로 제공한다(받는 방법은 2번과 3번). 나머지 영상은 공개하지 않고 관절만 올린다. 다른 사람(P)은 동의를 받아 관절만 공개한다.

### 스크립트

실행 순서대로 적었다. **굵은 글씨**가 최종 결과를 다시 만드는 데 필요한 것이고, 나머지는 라벨 작업과 비교 실험에 쓴 것이다.

| 단계 | 파일 | 하는 일 |
|---|---|---|
| 추출 | **`p1_create_raw_keypoints.py`** | 영상 → MediaPipe 관절 (3D world + 2D 화면). 원본 영상이 있을 때만 실행 |
| 전처리 | **`p1_2_post_processing.py`** | 높이 보정: 더 낮은 발을 바닥(y = 0)에 맞춤 |
| | **`p1_3_trajectory.py`** | 위치 복원: 화면 속 몸통 길이로 앞뒤 Z, 좌우 X를 구해 관절에 더함 |
| | `p1_4_smoothing.py` | 복원한 위치에 0.2초 EMA (실험 7의 입력. 최종 모델은 쓰지 않음) |
| | **`p1_9_new_clips.py`** | 추가 테스트 G·P·H·X에 위 전처리를 적용. P는 전용 거리 환산값 사용 |
| 라벨 | `label_tool.py` | 수동 라벨 도구. 영상을 프레임 단위로 넘기며 구간을 직접 표시 |
| | **`p1_8_merge_manual.py`** | 영상별 수동 라벨을 `clips_manual.csv` 하나로 합침 |
| | `p1_5_autolabel.py`, `label_signals.py` | 자동 라벨 초안 (대본 순서 + 속도·몸통 회전 속도). 1차 라벨 |
| | `p1_6_label_check.py`, `p1_7_apply_corrections.py`, `frame_viewer.py` | 자동 라벨 확인 그림, 검수 반영, 경계 확인용 뷰어 |
| | `compare_manual.py` | 수동 라벨과 자동 라벨 비교 (일치율, 경계 차이) |
| 데이터셋 | **`p2_create_dataset.py`** | 구간 라벨 → 프레임 라벨, 입력 3종(raw·traj·smooth)과 yaw를 영상별로 저장. 1초 창은 여기서 정의 |
| 학습 | **`p3_train.py`** | 모든 실험의 학습과 평가. 장소 하나 빼기 5겹, 시드 3개, 테스트 F |
| | `p3_rule.py` | 규칙 분류기 (학습 없음, 비교 기준) |
| 채점 | **`p3_eval.py`** | 저장된 모델로 G·P·H·X를 재학습 없이 채점 |
| | `p3_eval_p_ownK.py` | P를 전용 거리 환산값 없이 채점하면 얼마나 달라지는지 확인 |
| 분석 | **`p5_events.py`** | 회전 사건 지표: 감지율, 감지 시점, 분당 가짜 회전 |
| | **`p5_failures.py`** | 실패 분석 수치 → `failures.md` |
| | **`p6_figures.py`** | 보고서 그림과 실험 요약표(`experiments.md`) |
| 데모 | **`p4_follow_sim.py`** | 예측 라벨 → 큐 → 가상 Go2의 2D 경로 |
| | **`p7_mujoco_follow.py`** | 같은 경로를 MuJoCo로 3D 렌더링 (물리 시뮬레이션 아님) |
| | **`p8_demo.py`** | 데모 영상 제작 (원본 영상 필요) |
| 전체 | **`run_all.sh`** | 실험 0~8, 규칙 분류기, 사건 지표, 그림을 한 번에 실행 |
| 참고 | `p3_train_mlp.py`, `p4_predict.py` | 제공 베이스라인 코드 원본. 보고서의 실험에는 쓰지 않음 |

## 6. 재현을 위해 고정한 것

- 시드 0, 1, 2를 고정하고 평균 ± 표준편차로 보고한다.
- 라벨 세트(`LABEL_SET`)와 학습 장소(`TRAIN_PLACES`)는 환경 변수이고, 기본값이 보고서의 설정이다.
- 테스트 장소가 학습에 섞이면 코드가 중단된다.
