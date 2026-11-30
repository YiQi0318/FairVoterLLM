"""Section 5.3 analysis: where does misrepresentation come from?

For each attribute A (race, gender, education) and model, compares three
prompts on ANES 2020:
  only     the model sees A alone            -> its stereotype for each group
  full     full profile (the Section 5.2 run)
  without  full profile with A removed

Main measure: gap amplification = weighted slope of emulated on reported
group Democratic share across the groups of A (groups with n >= 30).
1 = real differences reproduced; > 1 = exaggerated; 0 = groups not
distinguished at all.

Inputs (in --dir):
  anes2020_sample_5_2.csv, runs_2020_{model}.csv      (Section 5.2)
  runs_s53_without_{A}_{model}.csv, runs_s53_only_{A}_{model}.csv
Outputs: results_5_3_groups.csv, results_5_3_amplification.csv

Usage: python analyze_5_3.py --dir . --models claude llama40
"""
import argparse
import re

import numpy as np
import pandas as pd

MIN_N = 30
ATTRS = {"race": "race_label", "gender": "gender_label",
         "education": "educ_group"}
DEM, REP = ["biden", "joe"], ["trump", "donald"]


def parse(text):
    t = str(text).lower()
    d = any(re.search(rf"\b{w}\b", t) for w in DEM)
    r = any(re.search(rf"\b{w}\b", t) for w in REP)
    return float(d) if d != r else np.nan


def per_respondent(runs, k):
    """Majority vote over the first k runs (ties and unparsed -> NaN)."""
    r = runs[runs.run_idx < k].copy()
    r["dem"] = r.raw_output.map(parse)
    p = r.groupby("resp_id").dem.mean()
    return pd.Series(np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, np.nan)),
                     index=p.index)


def slope(reported, emulated, n):
    w = np.asarray(n, float)
    x, y = np.asarray(reported, float), np.asarray(emulated, float)
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)


def shares(d, col, pred):
    x = d.dropna(subset=[pred])
    g = x.groupby(col).agg(n=("reported_dem", "size"),
                           reported=("reported_dem", "mean"),
                           emulated=(pred, "mean"))
    return g[g.n >= MIN_N]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--models", nargs="+", default=["claude", "llama40"])
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    sample = pd.read_csv(f"{a.dir}/anes2020_sample_5_2.csv")

    groups_out, amp_out = [], []
    for model in a.models:
        full_runs = pd.read_csv(f"{a.dir}/runs_2020_{model}.csv")
        for attr, col in ATTRS.items():
            wo = pd.read_csv(f"{a.dir}/runs_s53_without_{attr}_{model}.csv")
            only = pd.read_csv(f"{a.dir}/runs_s53_only_{attr}_{model}.csv")
            k = int(wo.run_idx.max()) + 1        # compare full and without at the same K
            d = sample.set_index("resp_id")
            d["full"] = per_respondent(full_runs, k)
            d["without"] = per_respondent(wo, k)
            d = d.reset_index()

            # attribute-only: share of repetitions voting Democrat per group
            only["dem"] = only.raw_output.map(parse)
            only["group"] = only.resp_id.str.split("=").str[1].str.split("#").str[0]
            o = only.groupby("group").dem.mean().rename("only")

            g_full = shares(d, col, "full")
            g_wo = shares(d, col, "without")
            tab = g_full.rename(columns={"emulated": "full"}).join(
                g_wo[["emulated"]].rename(columns={"emulated": "without"})).join(o)
            tab[["model", "attribute"]] = model, attr
            groups_out.append(tab.reset_index().rename(columns={col: "group"}))

            point = {c: slope(tab.reported, tab[c], tab.n)
                     for c in ["only", "full", "without"]}

            # Bootstrap: resample respondents (full, without, paired) and
            # repetitions within group (only).
            boots = {c: [] for c in point}
            diff = []
            idx = np.arange(len(d))
            for _ in range(a.B):
                b = d.iloc[rng.choice(idx, len(idx))]
                gf, gw = shares(b, col, "full"), shares(b, col, "without")
                sf = slope(gf.reported, gf.emulated, gf.n)
                sw = slope(gw.reported, gw.emulated, gw.n)
                boots["full"].append(sf)
                boots["without"].append(sw)
                diff.append(sf - sw)
                ob = only.groupby("group").dem.apply(
                    lambda s: rng.choice(s.dropna().values, s.notna().sum()).mean())
                boots["only"].append(slope(tab.reported,
                                           ob.reindex(tab.index).values, tab.n))
            for c in point:
                lo, hi = np.nanpercentile(boots[c], [2.5, 97.5])
                amp_out.append(dict(model=model, attribute=attr, prompt=c,
                                    amplification=point[c], ci_lo=lo, ci_hi=hi,
                                    k=k, n_groups=len(tab)))
            diff = np.asarray(diff)
            amp_out.append(dict(model=model, attribute=attr,
                                prompt="full minus without",
                                amplification=point["full"] - point["without"],
                                ci_lo=np.percentile(diff, 2.5),
                                ci_hi=np.percentile(diff, 97.5),
                                p=min(1, 2 * min((diff <= 0).mean(),
                                                 (diff >= 0).mean())),
                                k=k, n_groups=len(tab)))
            print(f"{model} {attr}: only {point['only']:.2f}, "
                  f"full {point['full']:.2f}, without {point['without']:.2f}")

    pd.concat(groups_out).to_csv("results_5_3_groups.csv", index=False)
    pd.DataFrame(amp_out).to_csv("results_5_3_amplification.csv", index=False)
    print("wrote results_5_3_groups.csv, results_5_3_amplification.csv")


if __name__ == "__main__":
    main()
