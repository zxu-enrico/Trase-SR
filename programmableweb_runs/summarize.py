"""Summarize the ProgrammableWeb runs with new seeds and 768 tokens (rank-128 recipe).

usage: python3 programmableweb_runs/summarize.py <repo> <runs>
  <repo>    Trase-SR checkout (for the published seed-42 files)
  <runs>    folder holding seed1/, seed2/, trunc768/ (programmableweb_runs/)
"""
import json
import os
import statistics as st
import sys

repo, pulled = sys.argv[1], sys.argv[2]
RUN = {"A": "A-labels", "D": "D-gpt-error", "E": "E-student-error"}

t42 = json.load(open(f"{repo}/results/test_metrics_rank128_8epochs.json"))["direct_recommendation"]["programmableweb"]
c42 = json.load(open(f"{repo}/results/training_curves_rank128_8epochs.json"))["runs"]["programmableweb"]


def mine(tag, cond):
    d = f"{pulled}/{tag}/programmableweb/{RUN[cond]}"
    if not os.path.exists(f"{d}/metrics_test.json"):
        return None
    test = json.load(open(f"{d}/metrics_test.json"))
    dev = {e: json.load(open(f"{d}/metrics_dev_epoch{e}.json")) for e in range(1, 9)
           if os.path.exists(f"{d}/metrics_dev_epoch{e}.json")}
    return test, dev


runs = {}  # (label, cond) -> (test, dev)
for c in "ADE":
    runs[("seed 42", c)] = (t42[c], {int(k): v for k, v in c42[c]["dev_by_epoch"].items()})
for tag, lab in (("seed1", "seed 1"), ("seed2", "seed 2")):
    for c in "AD":
        r = mine(tag, c)
        if r:
            runs[(lab, c)] = r
for c in "DE":
    r = mine("trunc768", c)
    if r:
        runs[("seed 42, 768 tokens", c)] = r

pct = lambda x: 100 * x
wrong = lambda m: m["wrong_in_catalog"] + m["wrong_not_in_catalog"]

print("## Test results (PW)\n")
print("| Run | Cond | Best epoch | F1 | Precision | Recall | Wrong |")
print("|---|---|---:|---:|---:|---:|---:|")
for (lab, c), (t, _) in runs.items():
    print(f"| {lab} | {c} | {t['epoch']} | {pct(t['f1']):.1f} | {pct(t['precision']):.1f} | {pct(t['recall']):.1f} | {wrong(t)} |")

print("\n## Three seeds (42, 1, 2), 384 tokens\n")
print("| Cond | F1 mean ± sd | Precision mean | Recall mean | Wrong mean |")
print("|---|---|---:|---:|---:|")
seeds = ("seed 42", "seed 1", "seed 2")
for c in "AD":
    ts = [runs[(s, c)][0] for s in seeds if (s, c) in runs]
    f = [pct(t["f1"]) for t in ts]
    print(f"| {c} (n={len(ts)}) | {st.mean(f):.1f} ± {st.stdev(f):.1f} | {st.mean(pct(t['precision']) for t in ts):.1f} | "
          f"{st.mean(pct(t['recall']) for t in ts):.1f} | {st.mean(wrong(t) for t in ts):.0f} |")
d = [pct(runs[(s, 'D')][0]["f1"] - runs[(s, 'A')][0]["f1"]) for s in seeds if (s, "D") in runs and (s, "A") in runs]
print(f"\nD − A per seed: {', '.join(f'{x:+.1f}' for x in d)}; mean {st.mean(d):+.1f}")

print("\n## Dev curves: recall is flat, precision swings\n")
print("| Run | Cond | Dev precision min–max | Dev recall min–max | Best dev F1 (epoch, precision) | Epoch-8 dev F1 |")
print("|---|---|---|---|---|---:|")
for (lab, c), (t, dev) in runs.items():
    P = [pct(v["precision"]) for v in dev.values()]
    R = [pct(v["recall"]) for v in dev.values()]
    be = max(dev, key=lambda e: dev[e]["f1"])
    e8 = f"{pct(dev[8]['f1']):.1f}" if 8 in dev else "–"
    print(f"| {lab} | {c} | {min(P):.1f}–{max(P):.1f} | {min(R):.1f}–{max(R):.1f} | "
          f"{pct(dev[be]['f1']):.1f} (e{be}, P {pct(dev[be]['precision']):.1f}) | {e8} |")

print("\n## Epoch-8 dev F1, D − A (no epoch selection)\n")
for s in seeds:
    if (s, "D") in runs and (s, "A") in runs:
        a, dd = runs[(s, "A")][1][8]["f1"], runs[(s, "D")][1][8]["f1"]
        print(f"- {s}: A {pct(a):.1f}, D {pct(dd):.1f}, D − A {pct(dd - a):+.1f}")
