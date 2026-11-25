"""r12 pre-GO weighter check (FHC), as r08's check 1 (studies/20261110_r08-loader-weight-check).

1. The weighter the loader builds (create_weighter on the loop-resolved effective config, fitted on the loader's own
   train population after drop_nan_rows) equals the agreed recipe, per sample: max |dw| against the independent
   reference() in tests/test_per_sample_weights.py, with parameters typed here from Oscar's 25 Nov table.
2. Strength numbers, with Oscar's laptop definitions (train rows, weights relative to the median event weight at
   1.9-2.1 GeV): max/peak and ESS per sample, S3 weight share at >= 8 GeV, w(1.05)/w(0.95) per sample.
   r11_r08-50ep (= r08 weights) is included as a reference row.
3. Validation rows (train-fitted weighter, as the loader applies it): ESS per sample.

Usage: python -I pcnumu/studies/20261125_r12-loader-weight-check/check_weights.py OUT_DIR
Refuses to overwrite OUT_DIR.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import polars as pl

CODE = "/data/nova/chow/transformerEE-pcnumu-loop"
sys.path[:0] = [CODE, CODE + "/pcnumu/loop", CODE + "/tests"]
import loop  # noqa: E402
from transformer_ee.dataloader.pl_dataset import drop_nan_rows, get_polars_df_from_file  # noqa: E402
from transformer_ee.utils.weights import create_weighter  # noqa: E402
from test_per_sample_weights import reference  # noqa: E402

# (lo, hi, ease, alpha) per sample, typed independently of the trial specs
REF = {
    "r12_flat-ext": {1: (0.5, 5.0, 1.5, 0.2), 2: (0.5, 6.0, 2.0, 0.1), 3: (0.5, 6.0, 2.5, 0.04)},
    "r12_flat-ext-s1none": {1: (0.5, 5.0, 1.5, 1e6), 2: (0.5, 6.0, 2.0, 0.1), 3: (0.5, 6.0, 2.5, 0.04)},
    "r11_r08-50ep": {1: (1.0, 5.0, 3.0, 0.05), 2: (1.0, 5.0, 3.0, 0.02), 3: (1.0, 5.0, 3.0, 0.02)},
}


def ess(w):
    return w.sum() ** 2 / (w ** 2).sum() / w.size


def main(out):
    if os.path.exists(out):
        sys.exit(f"{out} exists; refusing to overwrite")
    os.makedirs(out)
    cfgs = {t: loop.resolve(t)["fhc"] for t in REF}
    paths = {c["data_path"] for c in cfgs.values()}
    splits = {(c["split_column"], tuple(c["target"])) for c in cfgs.values()}
    assert len(paths) == 1 and len(splits) == 1, "trials do not share data/split/target"
    cfg0 = next(iter(cfgs.values()))
    df = get_polars_df_from_file(cfg0["data_path"])
    parts = {n: drop_nan_rows(df.filter(pl.col(cfg0["split_column"]) == n)) for n in ("train", "valid")}
    nfile = df.height
    del df
    y, s = (parts["train"][cfg0["target"][0]].to_numpy().astype(np.float64), parts["train"]["sample"].to_numpy())
    yv, sv = (parts["valid"][cfg0["target"][0]].to_numpy().astype(np.float64), parts["valid"]["sample"].to_numpy())
    print(f"FHC: {nfile} rows in file; train {y.size}, valid {yv.size} after drop_nan_rows")
    res = {}
    for t, ref in REF.items():
        wt = create_weighter(cfgs[t], y, sample=s)
        w, wv = wt.getweight(y, s), wt.getweight(yv, sv)
        print(f"== {t}")
        res[t] = {}
        for k, (lo, hi, ease, a) in ref.items():
            m, mv = s == k, sv == k
            wk, yk = w[m], y[m]
            d = float(np.abs(wk - reference(yk, lo, hi, ease, a)).max())
            peak = float(np.median(wk[(yk >= 1.9) & (yk < 2.1)]))
            r = dict(rows=int(m.sum()), max_dw=d, mean=float(wk.mean()), max_over_peak=float(wk.max() / peak),
                     min_over_peak=float(wk.min() / peak), ess=float(ess(wk)),
                     share_ge8=float(wk[yk >= 8].sum() / wk.sum()), rows_ge8=float((yk >= 8).mean()),
                     step=float(wt.getweight(1.05, k) / wt.getweight(0.95, k)),
                     weight_share_all=float(wk.sum() / w.sum()), valid_rows=int(mv.sum()), valid_ess=float(ess(wv[mv])))
            res[t][k] = r
            print(f"  S{k}: rows {r['rows']}, max|dw| vs recipe {d:.2e}, mean {r['mean']:.6f}, max/peak "
                  f"{r['max_over_peak']:.1f} (min/peak {r['min_over_peak']:.3f}), ESS {r['ess']:.1%}, weight share >=8 GeV "
                  f"{r['share_ge8']:.1%} (rows {r['rows_ge8']:.1%}), w(1.05)/w(0.95) {r['step']:.2f}, share of all train "
                  f"weight {r['weight_share_all']:.1%}; valid rows {r['valid_rows']}, valid ESS {r['valid_ess']:.1%}")
        print(f"  combined train ESS {ess(w):.1%}, valid ESS {ess(wv):.1%}")
    commit = subprocess.run(["git", "-C", CODE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", CODE, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    st = os.stat(cfg0["data_path"])
    prov = dict(script=os.path.abspath(__file__), commit=commit, dirty=dirty, command=" ".join(sys.argv),
                time=time.strftime("%Y-%m-%d %H:%M:%S"), data_path=cfg0["data_path"], data_size=st.st_size,
                data_mtime=st.st_mtime,
                config_sha256={t: hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
                               for t, c in cfgs.items()})
    json.dump(dict(provenance=prov, results=res), open(os.path.join(out, "weights.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
