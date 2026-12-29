"""Tables from the npz files of eval_hpatches.py. usage: summarize_hpatches.py <out>/<480|native>"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LARGE = {"i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding", "v_artisans", "v_astronautis", "v_talent"}


def warp(p, h):
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:]


def auc(err, t):
    e = np.sort(err)
    r = np.arange(1, len(e) + 1) / len(e)
    e, r = np.r_[0, e], np.r_[0, r]
    n = np.searchsorted(e, t)
    x, y = np.r_[e[:n], t], np.r_[r[:n], r[n - 1]]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / t)


def pair(z, i):
    h, sh = z[f"H{i}"], z["shapes"]
    a, b = z["k1"].astype(float), z[f"k{i}"].astype(float)
    r = {"n": (len(a) + len(b)) / 2}
    wa, wb = warp(a, h), warp(b, np.linalg.inv(h))
    va = ((wa >= 0) & (wa <= sh[i - 1][::-1] - 1)).all(1)
    vb = ((wb >= 0) & (wb <= sh[0][::-1] - 1)).all(1)
    r["post"] = (va.sum() + vb.sum()) / 2
    if va.any() and vb.any():
        da, db = cKDTree(b[vb]).query(wa[va])[0], cKDTree(wa[va]).query(b[vb])[0]
        r.update({f"rep{t}": ((da <= t).sum() + (db <= t).sum()) / (len(da) + len(db)) for t in (1, 3)})
    else:
        r.update(rep1=0., rep3=0.)
    for tag in ("", "c"):
        m = z[f"m{tag}{i}"]
        e = np.linalg.norm(wa[m[:, 0]] - b[m[:, 1]], axis=1)
        r["nm" + tag] = len(m)
        for t in range(1, 11):
            r[f"mma{tag}{t}"] = (e <= t).mean() if len(e) else 0.
        r["right" + tag] = (e <= 3).sum()
        r["ms1" + tag], r["ms3" + tag] = (e <= 1).sum() / max(r["n"], 1), (e <= 3).sum() / max(r["n"], 1)
        r["corner" + tag] = float(z[f"corner{tag}{i}"])
    return r


def main():
    d = Path(sys.argv[1])
    rows = defaultdict(list)
    for f in sorted(d.glob("*.npz")):
        seq, name, budget = f.stem.split("__")
        with np.load(f) as z:
            z = dict(z)
        for i in range(2, 7):
            rows[name, int(budget)].append((seq, pair(z, i)))
    for sub, keep in (("116", lambda s: True), ("108", lambda s: s not in LARGE), ("108 illum", lambda s: s not in LARGE and s[0] == "i"),
                      ("108 view", lambda s: s not in LARGE and s[0] == "v")):
        print(f"\n## {d.name}, sequences: {sub}")
        for (name, budget), v in rows.items():
            r = [x for s, x in v if keep(s)]
            g = {k: np.array([x[k] for x in r], float) for k in r[0]}

            def f(*ks):
                return "/".join(f"{g[k].mean():.3f}" for k in ks)
            print(f"{name:8s} top {budget or 'own':4} pairs {len(r)} kp {g['n'].mean():.0f} post {g['post'].mean():.0f} match {g['nm'].mean():.0f}"
                  f" right {g['right'].mean():.0f} | rep1/3 {f('rep1', 'rep3')} | MMA1/3/5/10 {f('mma1', 'mma3', 'mma5', 'mma10')}")
            for tag in ("", "c"):
                e = g["corner" + tag]
                print(f"      {'co-visible' if tag else 'all points'}: HEA1/3/5 " + "/".join(f"{(e <= t).mean():.3f}" for t in (1, 3, 5))
                      + " AUC1/3/5/10 " + "/".join(f"{auc(e, t):.3f}" for t in (1, 3, 5, 10))
                      + f" MMA1/3 {f('mma' + tag + '1', 'mma' + tag + '3')} MS1/3 {f('ms1' + tag, 'ms3' + tag)} matches {g['nm' + tag].mean():.0f}")
            if sub == "108":
                print("      MMA 1-10:", " ".join(f"{g[f'mma{t}'].mean():.3f}" for t in range(1, 11)))


if __name__ == "__main__":
    main()
