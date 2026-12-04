"""Compare ArtFusionNet (3 seeds) with the ResNet-50 baseline (3 seeds) and the CLIP probe, from saved predictions.

No GPU and no images needed. Run from the repository root after copying the ArtFusionNet run folders
(config.json + preds_*.csv) into results/artfusionnet/:

    python src/compare_artfusionnet.py
    python src/compare_artfusionnet.py --runs results/artfusionnet/artfusionnet_paper_seed{1,2,3} --tag paper

Before scoring it checks that every run used the same split file (SHA-256 d5bb835c8cd9526a), the same six
classes, and exactly the same test paintings and labels as the ResNet-50 baseline, and that no museum test
painting is on the removed-overlap list. It stops if any check fails.

Metrics (same definitions as src/final_analysis.py):
  balanced accuracy (mean per-style recall), macro-F1, per-style recall
  - per model: mean +- SD over seeds, painter-level bootstrap 95% CI (2,000 resamples, seed 0;
    seeds averaged inside each resample)
  - ArtFusionNet minus ResNet-50 (and minus CLIP probe): painter-level PAIRED bootstrap (same resampled
    painters for both models) 95% CI and two-sided bootstrap p; plus a Welch t-test on the 3 seed values
    (ResNet-50 vs ArtFusionNet only; seeds are not paired across models)
Sets: WikiArt test (all unseen painters by construction), Met and Rijksmuseum, all painters and unseen painters.
Unseen painters is the main museum comparison, as in the paper.

Writes results/artfusionnet/<tag>_summary.csv, <tag>_per_style_recall.csv, <tag>_paired.csv, <tag>_report.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPLIT_HASH = "d5bb835c8cd9526a"
B, RNG_SEED = 2000, 0
SETS = {"wikiart_test": "WikiArt test", "met": "Met", "rijks": "Rijksmuseum"}

split = pd.read_csv(ROOT / "data/final/wikiart_split.csv")
museum = pd.read_csv(ROOT / "data/final/museum_test.csv")
museum["uid"] = museum["museum"] + ":" + museum["id"].astype(str)
overlap = pd.read_csv(ROOT / "data/final/museum_wikiart_overlap.csv")
CLASSES = sorted(split["style"].unique())
SHORT = {c: c.replace(" (Late Renaissance)", "") for c in CLASSES}
C, IDX = len(CLASSES), {c: i for i, c in enumerate(CLASSES)}
PCOLS = [f"p_{c}" for c in CLASSES]

ARTIST = dict(zip(split["wikiart_idx"].astype(str), "w:" + split["artist_key"].astype(str)))
for uid, a in zip(museum["uid"], museum["artist"]):
    anon = (not isinstance(a, str)) or a.strip().lower() in ("", "unknown", "anonymous", "anoniem", "onbekend")
    ARTIST[uid] = f"anon:{uid}" if anon else "m:" + a
IMG2UID = dict(zip(split["image"], split["wikiart_idx"].astype(str)))
IMG2UID.update(dict(zip(museum["image"], museum["uid"])))
META = museum.set_index("uid")


# ---------------------------------------------------------------- loading + checks
def load_runs(dirs, k, label):
    frames = []
    for d in dirs:
        d = Path(d)
        cfg = json.loads((d / "config.json").read_text())
        assert cfg["split_file_sha256"] == SPLIT_HASH, f"{d}: split hash {cfg['split_file_sha256']} != {SPLIT_HASH}"
        assert cfg["classes"] == CLASSES, f"{d}: classes differ"
        assert not cfg.get("quick", False), f"{d}: quick test run, not a full run"
        f = pd.read_csv(d / f"preds_{k}.csv", dtype={"id": str})
        if k != "wikiart_test":
            f["id"] = k + ":" + f["id"].str.replace(f"{k}:", "", regex=False)
        frames.append(f.sort_values("id").reset_index(drop=True))
    for f in frames:
        assert (f["id"].values == frames[0]["id"].values).all(), f"{label} {k}: seeds scored different paintings"
    return frames[0]["id"].values, frames[0]["true"].map(IDX).values, np.stack([f[PCOLS].values for f in frames])


def load_probe(name, k):
    kk = "test" if k == "wikiart_test" else k
    f = pd.read_csv(RES / f"probes/preds_{name}_{kk}.csv")
    f["id"] = f["image"].map(IMG2UID)
    f = f.sort_values("id").reset_index(drop=True)
    return f["id"].values, f["style"].map(IDX).values, f[PCOLS].values[None]


# ---------------------------------------------------------------- metrics (as in final_analysis.py)
def metrics(y, P):
    p = P.argmax(1)
    present = [c for c in range(C) if (y == c).any()]
    rec = {CLASSES[c]: 100 * (p[y == c] == c).mean() for c in present}
    f1 = [2 * ((p == c) & (y == c)).sum() / max(1, (p == c).sum() + (y == c).sum()) for c in present]
    return dict(bal_acc=np.mean(list(rec.values())), macro_f1=100 * np.mean(f1), top1=100 * (p == y).mean()), rec


class PainterBoot:
    def __init__(self, y, preds, artists, W=None):
        self.ids, a = np.unique(artists, return_inverse=True)
        self.A = len(self.ids)
        self.N = np.zeros((self.A, C)); np.add.at(self.N, (a, y), 1)
        self.K, self.Q = [], []
        for p in preds:
            K = np.zeros((self.A, C)); Q = np.zeros((self.A, C))
            np.add.at(K, (a, y), (p == y)); np.add.at(Q, (a, p), 1)
            self.K.append(K); self.Q.append(Q)
        rng = np.random.default_rng(RNG_SEED)
        self.W = rng.multinomial(self.A, np.ones(self.A) / self.A, size=B) if W is None else W

    def bal_acc(self):
        n = self.W @ self.N
        return 100 * np.mean([np.nanmean(np.where(n > 0, (self.W @ K) / np.where(n > 0, n, 1), np.nan), 1)
                              for K in self.K], 0)

    def macro_f1(self):
        n = self.W @ self.N
        return 100 * np.mean([np.nanmean(np.where(n > 0, 2 * (self.W @ K) / np.maximum(n + self.W @ Q, 1), np.nan), 1)
                              for K, Q in zip(self.K, self.Q)], 0)


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def boot_p(d):
    """Two-sided bootstrap p-value for 'difference = 0'."""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[str(RES / f"artfusionnet/artfusionnet_seed{s}") for s in (1, 2, 3)])
    ap.add_argument("--baseline", nargs="+", default=[str(RES / f"runs/resnet50_seed{s}") for s in (1, 2, 3)])
    ap.add_argument("--name", default="ArtFusionNet")
    ap.add_argument("--tag", default="artfusionnet")
    ap.add_argument("--out", default=str(RES / "artfusionnet"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    NEW = args.name
    loaders = {"ResNet-50": lambda k: load_runs(args.baseline, k, "ResNet-50"),
               NEW: lambda k: load_runs(args.runs, k, NEW),
               "CLIP probe": lambda k: load_probe("clip", k)}
    DATA = {(m, k): fn(k) for m, fn in loaders.items() for k in SETS}

    # same paintings, same labels, no removed overlaps, museum labels unchanged
    removed = set(overlap["museum"].astype(str) + ":" + overlap["id"].astype(str)) if {"museum", "id"} <= set(overlap) else set()
    for k in SETS:
        ids0, y0, _ = DATA[("ResNet-50", k)]
        for m in loaders:
            ids, y, _ = DATA[(m, k)]
            assert (ids == ids0).all() and (y == y0).all(), f"{m} {k}: test paintings or labels differ from ResNet-50"
        if k != "wikiart_test":
            assert not (set(ids0) & removed), f"{k}: a removed WikiArt-overlap painting is in the test set"
            assert (META.loc[ids0, "style"].map(IDX).values == y0).all(), f"{k}: labels differ from museum_test.csv"
        else:
            sp = split.assign(uid=split["wikiart_idx"].astype(str)).set_index("uid")
            assert (sp.loc[ids0, "split"] == "test").all(), "WikiArt test predictions include non-test images"

    rows, rec_rows, pair_rows, report = [], [], [], []
    say = lambda *a: (print(*a), report.append(" ".join(map(str, a))))
    for k, kname in SETS.items():
        for g in (("all",) if k == "wikiart_test" else ("unseen", "all")):
            ids0 = DATA[("ResNet-50", k)][0]
            keep = np.ones(len(ids0), bool) if g == "all" else META.loc[ids0, "artist_group"].values == g
            arts = np.array([ARTIST[i] for i in ids0[keep]])
            boots = {}
            for m in loaders:
                _, y, P = DATA[(m, k)]
                y, P = y[keep], P[:, keep]
                per = [metrics(y, P[s]) for s in range(len(P))]
                pm = pd.DataFrame([p[0] for p in per]); pr = pd.DataFrame([p[1] for p in per])
                pb = PainterBoot(y, P.argmax(2), arts)
                boots[m] = (pb, y, P)
                ba, f1 = pb.bal_acc(), pb.macro_f1()
                sd = lambda s: s.std(ddof=1) if len(s) > 1 else 0.0
                rows.append(dict(model=m, set=kname, painters_group=g, n=len(y), painters=pb.A, seeds=len(P),
                                 bal_acc=pm.bal_acc.mean(), bal_acc_sd=sd(pm.bal_acc), bal_ci_low=ci(ba)[0], bal_ci_high=ci(ba)[1],
                                 macro_f1=pm.macro_f1.mean(), macro_f1_sd=sd(pm.macro_f1), f1_ci_low=ci(f1)[0], f1_ci_high=ci(f1)[1],
                                 top1=pm.top1.mean(), seed_bal_acc=";".join(f"{v:.1f}" for v in pm.bal_acc),
                                 seed_macro_f1=";".join(f"{v:.1f}" for v in pm.macro_f1)))
                for c in pr.columns:
                    rec_rows.append(dict(model=m, set=kname, painters_group=g, style=SHORT[c], n=int((y == IDX[c]).sum()),
                                         recall=pr[c].mean(), recall_sd=sd(pr[c]), seed_recall=";".join(f"{v:.1f}" for v in pr[c])))
            # paired: NEW minus each reference, same resampled painters
            pbn, y, Pn = boots[NEW]
            for ref in ("ResNet-50", "CLIP probe"):
                pbr, _, Pr = boots[ref]
                pbr2 = PainterBoot(y, Pr.argmax(2), arts, W=pbn.W)
                dba, df1 = pbn.bal_acc() - pbr2.bal_acc(), pbn.macro_f1() - pbr2.macro_f1()
                sn = [metrics(y, Pn[s])[0] for s in range(len(Pn))]
                sr = [metrics(y, Pr[s])[0] for s in range(len(Pr))]
                obs_ba = np.mean([s["bal_acc"] for s in sn]) - np.mean([s["bal_acc"] for s in sr])
                obs_f1 = np.mean([s["macro_f1"] for s in sn]) - np.mean([s["macro_f1"] for s in sr])
                t_p = (stats.ttest_ind([s["bal_acc"] for s in sn], [s["bal_acc"] for s in sr], equal_var=False).pvalue
                       if len(sn) > 1 and len(sr) > 1 else np.nan)
                pair_rows.append(dict(comparison=f"{NEW} - {ref}", set=kname, painters_group=g, n=len(y),
                                      d_bal_acc=obs_ba, d_bal_ci_low=ci(dba)[0], d_bal_ci_high=ci(dba)[1], d_bal_boot_p=boot_p(dba),
                                      d_macro_f1=obs_f1, d_f1_ci_low=ci(df1)[0], d_f1_ci_high=ci(df1)[1], d_f1_boot_p=boot_p(df1),
                                      seed_welch_t_p=t_p))

    summ, rec, pair = pd.DataFrame(rows), pd.DataFrame(rec_rows), pd.DataFrame(pair_rows)
    summ.round(3).to_csv(out / f"{args.tag}_summary.csv", index=False)
    rec.round(2).to_csv(out / f"{args.tag}_per_style_recall.csv", index=False)
    pair.round(4).to_csv(out / f"{args.tag}_paired.csv", index=False)

    say(f"{NEW} vs ResNet-50 (3 seeds each) and the CLIP probe. Runs: {', '.join(Path(r).name for r in args.runs)}")
    say("Checks passed: split hash, classes, identical test paintings and labels, no removed overlaps.\n")
    say("Balanced accuracy and macro-F1 (%), mean +- SD over seeds [painter-level 95% CI]")
    for _, r in summ.iterrows():
        say(f"  {r.set:<13} {r.painters_group:<7} {r.model:<13} n={r.n:<5} bal acc {r.bal_acc:5.1f} +- {r.bal_acc_sd:3.1f} "
            f"[{r.bal_ci_low:4.1f}, {r.bal_ci_high:4.1f}]   macro-F1 {r.macro_f1:5.1f} +- {r.macro_f1_sd:3.1f} "
            f"[{r.f1_ci_low:4.1f}, {r.f1_ci_high:4.1f}]")
    say(f"\nDifferences ({NEW} minus reference), painter-level paired bootstrap 95% CI and p")
    for _, r in pair.iterrows():
        say(f"  {r.set:<13} {r.painters_group:<7} {r.comparison:<28} bal acc {r.d_bal_acc:+5.1f} [{r.d_bal_ci_low:+5.1f}, "
            f"{r.d_bal_ci_high:+5.1f}] p={r.d_bal_boot_p:.3f}   macro-F1 {r.d_macro_f1:+5.1f} [{r.d_f1_ci_low:+5.1f}, "
            f"{r.d_f1_ci_high:+5.1f}] p={r.d_f1_boot_p:.3f}" + (f"   seed Welch p={r.seed_welch_t_p:.2f}" if r.seed_welch_t_p == r.seed_welch_t_p else ""))
    say("\nPer-style recall (%), mean +- SD over seeds")
    piv = rec.assign(v=rec.recall.round(1).astype(str) + " +- " + rec.recall_sd.round(1).astype(str))
    for (s, g), d in piv.groupby(["set", "painters_group"], sort=False):
        say(f"\n  {s}, {g} painters")
        say("  " + d.pivot(index="style", columns="model", values="v")[list(loaders)].to_string().replace("\n", "\n  "))
    say("\nA difference counts as an improvement only if its paired 95% CI is above zero. Unseen painters is the main museum test.")
    (out / f"{args.tag}_report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
