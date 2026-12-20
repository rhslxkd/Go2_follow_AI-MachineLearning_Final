#!/bin/bash
# 실험 0~8 전체를 한 라벨 세트로 처음부터 다시 돌린다 (설정은 자동 라벨 때와 완전히 같음)
#   사용: bash scripts/run_all.sh manual      (결과: results_manual/, checkpoints_manual/)
#         bash scripts/run_all.sh auto        (기존 results/ 를 다시 만든다. 보통은 필요 없음)
#   맥 CPU 기준 약 1.5~2시간. 중간에 끊기면 끝난 실험 줄을 지우고 다시 실행하면 된다
set -e
export LABEL_SET=${1:?"라벨 세트를 주세요: manual 또는 auto"}   # 보고서 본문 = manual
cd "$(dirname "$0")/.."
T="python scripts/p3_train.py"
[ "$LABEL_SET" = manual ] && python scripts/p1_8_merge_manual.py
python scripts/p2_create_dataset.py

$T --name exp0_baseline    --input raw  --stride 15 --model mlp
$T --name exp1_traj        --input traj --stride 15 --model mlp
$T --name exp2_stride5     --input traj --stride 5  --model mlp
$T --name exp3_weighted    --input traj --stride 5  --model mlp --loss weighted
$T --name exp4_yaw         --input traj --stride 5  --model mlp --yaw
for m in mlp cnn rnn lstm lstm_attn transformer; do
  $T --name exp5_$m        --input traj --stride 5  --model $m --yaw --norm
done
$T --name exp5_lstm_nonorm --input traj --stride 5  --model lstm --yaw
$T --name exp6_mirror      --input traj --stride 5  --model lstm --yaw --norm --mirror
$T --name exp7_smooth      --input smooth --stride 5 --model lstm --yaw --norm
$T --name exp8_h0          --input traj --stride 5  --model lstm --yaw --norm --horizon 0
$T --name exp8_h15         --input traj --stride 5  --model lstm --yaw --norm --horizon 15
$T --name exp8_mlp_h15     --input traj --stride 5  --model mlp --yaw --horizon 15      # 최종 모델(실험 4 MLP)로 예측 시점 비교
python scripts/p3_rule.py

for s in val test; do
  python scripts/p5_events.py exp4_yaw exp8_mlp_h15 exp5_mlp exp5_lstm_nonorm exp8_h0 exp8_h15 rule --split $s
done
python scripts/p6_figures.py
echo "끝: results_${LABEL_SET}/ (auto 는 results/)"
