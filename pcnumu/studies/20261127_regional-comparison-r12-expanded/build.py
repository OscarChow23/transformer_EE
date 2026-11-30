"""Render one FHC regional comparison from archived summaries and three saved scorecards."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
from pcnumu.core import data, regional as rg, report, style
from pcnumu.eval import compare

ROOT = Path("/data/nova/chow/pcnumu-analysis/studies")
ARCHIVES = (
    "20261117_regional-comparison-v2",
    "20261123_regional-comparison-r10-r11",
    "20261126_regional-comparison-r12-flat",
    "20261126_regional-comparison-r12-lr",
)
MODES = ("23", "3", "2", "1")
MORE = (
    ("r07", "r07_s1-subsample", "scorecard"),
    ("flat-ext-s1none", "r12/r12_flat-ext-s1none", compare.PICKED),
    ("flat-ext-s1none-ES", "r12/r12_flat-ext-s1none-earlystop", "scorecard"),
)
ORDER = (
    "r05", "r06", "r07", "r08", "r08-50ep", "r09", "cosFG", "cosFG-50ep",
    "A", "A-flat8", "Ccap10", "B2n", "B2n-lin-P6.25", "B2n-lin-P12.5",
    "flat-ext", "flat-ext-ES", "flat-ext-s1none", "flat-ext-s1none-ES",
)


def archive_for(sample):
    measured, models, sources = {}, {}, []
    first = None
    for name in ARCHIVES:
        path = ROOT / name / "fhc" / f"s{sample}" / "summary.json"
        raw = path.read_bytes()
        current = json.loads(raw)
        sources.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
        if first is None:
            first = current
        for field in ("schema", "horn", "sample", "cuts", "bootstrap", "ellipse", "oscillation"):
            assert first[field] == current[field], (path, field)
        for field in ("dataset", "test_fingerprint_sha256"):
            assert first["provenance"][field] == current["provenance"][field], (path, field)
        for model in current["provenance"]["models"]:
            label = model["label"]
            result = current["results"][label]
            if label in measured:
                assert measured[label] == result, (path, label)
                assert models[label]["scorecard_sha256"] == model["scorecard_sha256"], (path, label)
            measured[label] = result
            models[label] = model
    return first, measured, models, sources


def calculate(sample, archives, ref, more, order=ORDER, reference="r08-50ep"):
    saved, results, models, sources = archives
    assert saved["provenance"]["test_fingerprint_sha256"] == ref["fp"]
    cuts = saved["cuts"]
    keep = np.isin(ref["smp"], list(sample))
    energy = ref["true"]["trueE"][keep]
    lepton_energy = ref["true"]["trueLepE"][keep]
    a, b = (saved["ellipse"][f"{axis}_percent"] for axis in ("a", "b"))
    events, check = {}, []
    for model in more:
        label = model["label"]
        pred = model["pred_all"]["trueE"][keep]
        rel = compare.relative_error(pred, energy)
        lepton_rel = compare.relative_error(model["pred_all"]["trueLepE"][keep], lepton_energy)
        events[label] = dict(p=pred, r=rel, inside=compare.inside_ellipse(100 * rel, 100 * lepton_rel, a, b))
        check.extend(compare.legacy_check(model, ref["smp"], ref["true"], dict(a_percent=a, b_percent=b), k)
                     for k in sample)
        models[label] = {key: model[key] for key in ("label", "trial", "model_dir", "scorecard_sha256", "hashes")}
        models[label].update(scorecard=model["scorecard_path"], seed=model["cfg"]["seed"])
    weights = {
        "unosc": np.ones(energy.size),
        "osc": compare.osc.p_mumu(energy, compare.osc.ASIMOV_Z, antineutrino=False, matter=True),
    }
    point = {label: rg.model_metrics(energy, e["r"], e["inside"], e["p"], cuts, weights)
             for label, e in events.items()}
    check.extend(rg.count_checks(point, energy, cuts))
    failed = [c for c in check if not c["passed"]]
    if failed:
        raise ValueError(f"Sample {sample} verification failed: {failed}")
    bootstrap = saved["bootstrap"]
    reps = rg.paired_bootstrap(
        energy, events, bootstrap["n_boot"], bootstrap["seed"], cuts, weights=weights,
        progress=lambda n: print(f"S{sample} bootstrap {n}/{bootstrap['n_boot']}", flush=True),
    )
    added, _ = rg.summarise(point, reps, next(iter(point)), cuts)
    results.update(added)
    assert set(results) == set(models) == set(order)
    for window in rg.stat_windows(cuts):
        key = f"n|{rg.wkey(window)}"
        assert len({model[key]["value"] for model in results.values()}) == 1, (sample, key)
    out = {key: saved[key] for key in ("horn", "sample", "cuts", "bootstrap", "ellipse", "oscillation", "truth_population")}
    out.update(models=list(order), reference_model=reference, results=results, input_summaries=sources,
               input_models=[models[label] for label in order], checks=check,
               test_fingerprint=ref["fp"], dataset=saved["provenance"]["dataset"])
    return out


def bar_panels(summary, out, metric, ylabel, windows, count_metric, signed):
    name = compare.sample_label(summary["sample"])
    values = compare.series(summary, metric, windows, count_metric)
    cols = 2
    rows = (len(windows) + 1) // cols
    height = 2.0 + 0.27 * len(ORDER)
    fig, axes = style.figure(ncols=cols, nrows=rows, sharex=True, sharey=True,
                            size=(13.4, height * rows), squeeze=False, layout="constrained")
    all_values = np.concatenate([v.ravel() for _, v in values])
    lo, hi = min(0.0, np.nanmin(all_values)), max(0.0, np.nanmax(all_values))
    margin = 0.15 * (hi - lo)
    labels = []
    for j, (ax, (heading, series)) in enumerate(zip(axes.flat, values)):
        y = np.arange(len(ORDER))
        v, low, high = series.T
        assert np.isfinite(series).all()
        bars = ax.barh(y, v, height=0.64, color=style.BARS[j], edgecolor=style.INK, linewidth=0.7, zorder=2)
        assert [bar.get_width() for bar in bars] == v.tolist()
        ax.hlines(y, low, high, color=style.INK, lw=0.9, zorder=3)
        ax.vlines(low, y - 0.11, y + 0.11, color=style.INK, lw=0.9, zorder=3)
        ax.vlines(high, y - 0.11, y + 0.11, color=style.INK, lw=0.9, zorder=3)
        if signed:
            ax.axvline(0, color=style.INK, linewidth=0.85, zorder=1)
        for bar_y, val, lower, upper in zip(y, v, low, high):
            sign = 1 if val >= 0 else -1
            text = (f"{val:+.2f}" if signed else f"{val:.2f}").replace("-", "−")
            tip = max(val, upper) if sign > 0 else min(val, lower)
            labels.append((ax, ax.annotate(text, (tip, bar_y), xytext=(4 * sign, 0),
                                          textcoords="offset points", ha="left" if sign > 0 else "right",
                                          va="center", fontsize=9, annotation_clip=False)))
        ax.set_yticks(y, ORDER, fontsize=9)
        ax.set_ylim(len(ORDER) - 0.55, -0.55)
        ax.set_xlim(lo - margin if signed else 0, hi + margin)
        ax.tick_params(axis="y", which="both", length=0, labelleft=j % cols == 0)
        style.header(ax, heading, f"FHC · {name}")
        style.labels(ax, ylabel, None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, label in labels:
        bounds = label.get_window_extent(renderer)
        assert ax.bbox.x0 <= bounds.x0 <= bounds.x1 <= ax.bbox.x1, label.get_text()
    assert len(labels) == len(ORDER) * len(windows)
    style.save(fig, out, metric, caption=(
        f"FHC {name} test events, unoscillated with unit weights. Each panel uses the displayed true-energy "
        "window. Bar labels show percent to two decimal places; horizontal lines mark central 68% bootstrap "
        "intervals from 500 event resamples. The intervals describe finite test events for each saved checkpoint. "
        "See plot_data.json for full precision and the trained model and checkpoint behind each row."
    ))


def contamination(summary, out):
    cuts = summary["cuts"]
    edges = cuts["reco_bins"]
    yw = np.arange(len(ORDER) + 1) - 0.5
    fig, axes = style.figure(ncols=2, nrows=2, size=(13.4, 12), sharex=True, sharey=True, layout="constrained")
    # Keep the standard contamination plot's logarithmic percentage scale.
    norm = LogNorm(*compare.YLIM_BINNED)
    for row, weighting in enumerate(("unosc", "osc")):
        for col, source in enumerate(cuts["migration_sources"]):
            ax = axes[row, col]
            keys = [rg.vkey("contam", weighting, rg.wkey(source), rg.wkey(window))
                    for window in rg.reco_bin_windows(cuts)]
            values = np.array([[100 * ent["value"] if ent["band_method"] in ("bootstrap", "wilson_raw_counts_scaled")
                                else np.nan for ent in (summary["results"][model][key] for key in keys)]
                               for model in ORDER])
            image = ax.pcolormesh(edges, yw, values, norm=norm, rasterized=True)
            ax.set_yticks(np.arange(len(ORDER)), ORDER, fontsize=9)
            ax.set_ylim(len(ORDER) - 0.5, -0.5)
            ax.tick_params(axis="y", which="both", length=0, labelleft=col == 0)
            tag = "Unit weights" if weighting == "unosc" else "Oscillated (Asimov Z)"
            style.header(ax, compare.tex(source), tag)
            if row == 1:
                style.labels(ax, style.E_RECO, None)
    fig.colorbar(image, ax=axes, label="Fraction of reco bin [%]")
    name = compare.sample_label(summary["sample"])
    style.save(fig, out, "contamination", caption=(
        f"FHC {name} test events. Each cell is the percentage of the reconstructed-energy bin made up by the "
        "true-energy source shown above its panel. The rows within each panel are the compared models. "
        "Blank cells have no observed source events or an undefined denominator. Per-bin values, bounds and "
        f"counts are in plot_data.json. {compare.CAVEAT}"
    ))


def render(out, summary):
    out.mkdir(parents=True)
    cuts = summary["cuts"]
    (out / "plot_data.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    for name, title, ylabel, metric, windows, count, signed in compare.plot_specs(cuts):
        if name in ("resolution", "bias"):
            bar_panels(summary, out, metric, ylabel, windows, count, signed)
        else:
            series = compare.series(summary, metric, windows, count)
            compare.grouped(summary, out, name, title, ylabel, series, compare.limits([series], signed), signed)
    loaded = [(out, summary, None)]
    compare.contribution_block_figure(summary, out, compare.contribution_block_ylim(loaded))
    contamination(summary, out)
    sections = [f"# FHC {compare.sample_label(summary['sample'])} regional values", "",
                "Values are percent. Brackets give central 68% intervals from 500 test-event bootstrap resamples.", ""]
    for _, title, _, metric, windows, count, _ in compare.plot_specs(cuts):
        header = ["Model"] + [f"{compare.txt(w)} GeV (N={compare.get(summary, 'r08-50ep', count, w)['value']:,})"
                              for w in windows]
        rows = [[model] + [compare.cell(compare.get(summary, model, metric, w)) for w in windows] for model in ORDER]
        sections.extend([f"## {title}", "", report.table(header, rows), ""])
    (out / "comparison.md").write_text("\n".join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        sys.exit(f"Refusing to overwrite {out}")
    archives = {sample: archive_for(sample) for sample in MODES}
    compare.MODEL_SETS["expanded-new"] = dict(reference="r07", models=MORE)
    more = compare.resolve_models("fhc", compare.RUNS_ROOT, "expanded-new")
    ref, id_scan = compare.load_all(more, "123")
    style.use()
    out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=3) as workers:
        work = {workers.submit(calculate, sample, archives[sample], ref, more): sample for sample in MODES}
        for task in as_completed(work):
            sample = work[task]
            render(out / "fhc" / f"s{sample}", task.result())
            print(f"Rendered sample {sample}", flush=True)
    settings = dict(script=str(HERE), code=data.code_version(),
                    code_sha256=data.code_hashes(str(HERE), compare.__file__),
                    command=shlex.join([sys.executable, "-B", "-I"] + sys.argv),
                    test_fingerprint=ref["fp"], id_scan=id_scan,
                    input_summaries={sample: archives[sample][-1] for sample in MODES},
                    added_scorecards=[dict(path=m["scorecard_path"], sha256=m["scorecard_sha256"]) for m in more])
    (out / "provenance.json").write_text(json.dumps(settings, indent=2) + "\n")
    readme = [
        "# FHC regional comparison, r05–r12", "",
        f"{len(ORDER)} saved model and checkpoint variants on the same FHC test events. Each resolution "
        "and signed bias bar carries its value to two decimal places.", "",
        "| Sample | Resolution | Bias | Ellipse | Migration rate | Contamination | Feed-down 1–3 GeV | Feed-down 1–4 GeV | Values |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    plots = ("resolution", "bias", "ellipse", "migration_rate", "contamination",
             "migration_contribution_reco1-3", "migration_contribution_reco1-4")
    for sample in ("1", "2", "3", "23"):
        path = f"fhc/s{sample}"
        links = [f"[PNG]({path}/{name}.png) · [PDF]({path}/{name}.pdf)" for name in plots]
        readme.append("| " + " | ".join([compare.sample_label(sample), *links, f"[Table]({path}/comparison.md)"]) + " |")
    readme.extend(["", "The r07 and both S1-unweighted rows were evaluated from the saved scorecards. Other rows "
                   "reuse the earlier regional studies. All use the same regional cuts and 500 event-bootstrap "
                   "resamples. Intervals describe finite test events for each fixed checkpoint.", "",
                   "The B2n period-25 and amplitude-0.9 trainings had no saved regional-comparison scorecards "
                   "under the smoothed validation rule when this collection was built.", "",
                   "Input summaries, scorecard hashes and the generation command are in [provenance.json](provenance.json). "
                   "The figure data, at full precision, are in each sample’s plot_data.json.", ""])
    (out / "README.md").write_text("\n".join(readme))


if __name__ == "__main__":
    main()
