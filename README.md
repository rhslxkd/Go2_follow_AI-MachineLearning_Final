# AI/ML Final Project

## 1. Python version + install

Python 3.9

```bash
pip install -r requirements.txt
```

## 2. Training

원본 영상은 레포에 없으므로 `data/raw_keypoints/`에서 시작합니다.

```bash
python scripts/p1_2_post_processing.py   # 높이 보정 (끝나면 Viser 뷰어가 뜸, Ctrl+C 로 종료)
python scripts/p1_3_trajectory.py        # 궤적 복원
python scripts/p1_4_smoothing.py         # 스무딩
python scripts/p2_create_dataset.py      # 데이터셋 생성
python scripts/p3_train_mlp.py           # MLP 학습 → checkpoints/best_mlp.pth
```

## 3. Demo

```bash
python scripts/p4_predict.py             # 예측 + Viser 재생
```

## 4. Results

추가 예정
