"""Paired bootstrap significance and the name-leakage split for TRACE-SR test predictions. CPU only, read-only.

python significance.py /path/to/Trase-SR /path/to/predictions_root [out_dir] [--split test] [--n 10000]

predictions_root holds the per-query files that train/predict.py writes (they are git-ignored, so they live on the
machine that ran the models):  <root>/<dataset>/<run>/predictions_<split>.jsonl,  run in A-labels, B-gpt-gold,
C-student-gold, D-gpt-error, E-student-error (a folder named just A..E works too). Missing files are skipped.

1. Paired bootstrap: resample test queries with replacement (the same queries for both conditions), recompute micro-F1
   of X and of A, and report the mean difference, its 95% interval and a two-sided p-value. Same for precision/recall.
2. Leakage split: a query "leaks" when its request text names one of its gold APIs. F1 and
   the X - A difference are reported on the leaking and the clean queries separately, each with a bootstrap interval.
Scoring is the repository's own (tools/evaluate.py): the recomputed F1 is checked against results/test_metrics*.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("repo"); _ap.add_argument("predictions"); _ap.add_argument("out", nargs="?")
_ap.add_argument("--split", default="test"); _ap.add_argument("--n", type=int, default=10000)
_a = _ap.parse_args()
SPLIT, N_BOOT = _a.split, _a.n
REPO, PRED = Path(_a.repo).resolve(), Path(_a.predictions).resolve()
OUT = Path(_a.out or Path(__file__).parent / "out").resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
from tools.data import DATASETS, load, read_jsonl  # noqa: E402
from tools.evaluate import scores  # noqa: E402
from tools.mapping import Catalog, key  # noqa: E402

NAMES = {"programmableweb": "ProgrammableWeb", "apibench_java": "APIBench-Q Java", "apibench_python": "APIBench-Q Python"}
RUNS = {"A": "A-labels", "B": "B-gpt-gold", "C": "C-student-gold", "D": "D-gpt-error", "E": "E-student-error"}
RNG = np.random.default_rng(0)


# --- leakage rule -------------------------------------------------------------------------------
def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def short_forms(name):
    base = re.sub(r"\(.*?\)", "", name).replace("::", ".").replace("#", ".").strip()
    forms = {name, base, re.sub(r"\s+API$", "", base, flags=re.I)}
    parts = base.split(".")
    if len(parts) >= 2:
        forms.add(".".join(parts[-2:]))
    return {norm(f) for f in forms if len(norm(f)) >= 3}


def mentioned(name, text_norm):
    return any(re.search(r"(?<![a-z0-9])" + re.escape(f) + r"(?![a-z0-9])", text_norm) for f in short_forms(name))


# --- per-query counts, scored exactly like tools/evaluate.scores ----------------------------------------------------
def counts(rows, catalog):
    """-> {id: (hits, n_predicted, n_gold)}"""
    out = {}
    for row in rows:
        gold = {catalog.identity(catalog.apis[g]) for g in row["gold"]}
        predicted = {catalog.identity(catalog.apis[p["api_id"]]) if p["api_id"] else "?" + key(p["name"])
                     for p in row["predicted"]}
        out[row["id"]] = (len(gold & predicted), len(predicted), len(gold))
    return out


def prf(h, p, g):
    """micro precision, recall, F1 from summed counts; works on arrays of bootstrap sums."""
    prec = np.divide(h, np.maximum(p, 1)); rec = np.divide(h, np.maximum(g, 1))
    f1 = np.where(h > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return prec, rec, f1


def boot_sums(mat, idx):
    """mat: (n_queries, 3) counts; idx: (N_BOOT, n) resampled rows -> three (N_BOOT,) sums."""
    s = mat[idx].sum(axis=1)
    return s[:, 0], s[:, 1], s[:, 2]


def paired(x, a, idx):
    """bootstrap X - A for P, R, F1 -> dict of (point, lo, hi, p)."""
    px, pa = prf(*boot_sums(x, idx)), prf(*boot_sums(a, idx))
    fx, fa = prf(*x.sum(0)), prf(*a.sum(0))
    res = {}
    for k, name in enumerate(["precision", "recall", "f1"]):
        d = px[k] - pa[k]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        res[name] = (float(fx[k] - fa[k]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(p))
    return res


def ci(x, idx):
    f = prf(*boot_sums(x, idx))[2]
    return float(prf(*x.sum(0))[2]), float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))


def find(ds, cond):
    for name in (RUNS[cond], cond):
        p = PRED / ds / name / f"predictions_{SPLIT}.jsonl"
        if p.exists():
            return p
    return None


def pts(v):
    return f"{100 * v:+.1f}"


def main():
    published = {}
    for f in sorted((REPO / "results").glob("test_metrics*.json")):
        published[f.name] = json.loads(f.read_text())["direct_recommendation"]
    report, lines = {}, [f"# Paired bootstrap and leakage split ({SPLIT}, {N_BOOT} resamples, seed 0)\n"]
    for ds in DATASETS:
        files = {c: find(ds, c) for c in RUNS}
        files = {c: p for c, p in files.items() if p}
        if "A" not in files:
            lines.append(f"## {NAMES[ds]}\n\nno A predictions; skipped.\n")
            continue
        samples, apis = load(ds, SPLIT)
        catalog = Catalog(apis)
        leak = {s["id"]: any(mentioned(g["name"], norm(s["request"])) for g in s["gold_apis"]) for s in samples}
        per = {}
        check = []
        for c, path in files.items():
            rows = read_jsonl(path)
            per[c] = counts(rows, catalog)
            f1 = scores(rows, catalog)["f1"]
            match = [n for n, m in published.items() if c in m.get(ds, {}) and abs(m[ds][c]["f1"] - f1) < 5e-4]
            check.append(f"{c} {100 * f1:.1f} ({', '.join(match) or 'matches no published file'})")
        ids = sorted(set.intersection(*(set(v) for v in per.values())))
        mats = {c: np.array([per[c][i] for i in ids], dtype=float) for c in per}
        lk = np.array([leak.get(i, False) for i in ids])
        n = len(ids)
        idx = RNG.integers(0, n, size=(N_BOOT, n))
        sub_idx = {}
        for name, mask in (("leak", lk), ("clean", ~lk)):
            rows_ = np.flatnonzero(mask)
            sub_idx[name] = rows_[RNG.integers(0, len(rows_), size=(N_BOOT, len(rows_)))] if len(rows_) else None
        r = {"queries": n, "leak_share": float(lk.mean()), "recomputed_f1": check, "conditions": {}}
        lines += [f"## {NAMES[ds]}\n", f"{n} queries scored in every condition; {lk.sum()} ({lk.mean():.1%}) name a gold API.",
                  f"Recomputed F1: {'; '.join(check)}\n",
                  "| Cond | F1 [95% CI] | F1 − A [95% CI] | p | Prec − A (p) | Rec − A (p) | Leak: F1, − A | Clean: F1, − A |",
                  "|---|---|---|---:|---|---|---|---|"]
        for c in mats:
            f, lo, hi = ci(mats[c], idx)
            row = {"f1": (f, lo, hi)}
            cells = [c, f"{100 * f:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"]
            if c == "A":
                cells += ["–", "–", "–", "–"]
            else:
                d = paired(mats[c], mats["A"], idx)
                row["vs_A"] = d
                f_ = d["f1"]
                cells += [f"{pts(f_[0])} [{pts(f_[1])}, {pts(f_[2])}]", f"{f_[3]:.3f}",
                          f"{pts(d['precision'][0])} ({d['precision'][3]:.3f})", f"{pts(d['recall'][0])} ({d['recall'][3]:.3f})"]
            for name, mask in (("leak", lk), ("clean", ~lk)):
                if sub_idx[name] is None:
                    cells.append("–"); continue
                x = mats[c][mask]
                fs = float(prf(*x.sum(0))[2])
                if c == "A":
                    row[name] = {"f1": fs}; cells.append(f"{100 * fs:.1f}"); continue
                full = np.zeros_like(mats[c]); full[mask] = x  # rows outside the subset never get drawn
                fa = np.zeros_like(mats["A"]); fa[mask] = mats["A"][mask]
                d = paired(full, fa, sub_idx[name])["f1"]
                row[name] = {"f1": fs, "vs_A": d}
                cells.append(f"{100 * fs:.1f}, {pts(d[0])} [{pts(d[1])}, {pts(d[2])}]")
            r["conditions"][c] = row
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        report[ds] = r
    (OUT / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "significance.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
