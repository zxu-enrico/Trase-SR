# ProgrammableWeb runs: seeds 1 and 2, and 768 tokens

These runs complement the seed-42 results in `results/test_metrics_rank128_8epochs.json`. They use the same rank-128 recipe at commit `c80c60f` and change only the seed or the explanation limit. Nothing in the rest of the repository depends on this folder.

| Folder | Conditions | Seed | Explanation limit |
|---|---|---:|---:|
| `seed1/` | A, D | 1 | 384 tokens |
| `seed2/` | A, D | 2 | 384 tokens |
| `trunc768/` | D, E | 42 | 768 tokens |

## Test results

| Run | Condition | Epoch kept | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| seed 1 | A | 5 | 56.9 | 56.8 | 57.0 |
| seed 1 | D | 8 | 55.2 | 53.0 | 57.6 |
| seed 2 | A | 4 | 57.8 | 58.9 | 56.8 |
| seed 2 | D | 3 | 58.3 | 65.4 | 52.5 |
| seed 42, 768 tokens | D | 1 | 54.0 | 56.6 | 51.7 |
| seed 42, 768 tokens | E | 6 | 57.4 | 59.2 | 55.6 |

Over seeds 42, 1 and 2, D minus A is +3.6, −1.7 and +0.4 F1 (mean +0.8). The difference is not significant for seed 1 (p = 0.15) or seed 2 (p = 0.80); seed 42 was not tested. Raising the explanation limit to 768 tokens did not improve F1, with one run per condition.

## Files

Each run folder has `metrics_test.json`, `metrics_dev_epoch1.json` to `metrics_dev_epoch8.json`, and `predictions_test.jsonl`. Model weights for these runs are not included.

## Reproduce

Training, for example seed 1, condition D:

```bash
python train/sft.py --dataset programmableweb --condition D --seed 1 --epochs 8 \
  --lr 1e-4 --lora-r 128 --lora-alpha 256 --lora-dropout 0.05 --batch-size 8 --grad-accum 4 \
  --max-len 1024 --weight-decay 0.01 --warmup 0.05 --explanation-tokens 384
python train/predict.py --dataset programmableweb --condition D --split test
```

Summary tables and significance tests, from the repository root:

```bash
python programmableweb_runs/summarize.py . programmableweb_runs
python programmableweb_runs/significance.py . programmableweb_runs/seed1 /tmp/significance_seed1
```
