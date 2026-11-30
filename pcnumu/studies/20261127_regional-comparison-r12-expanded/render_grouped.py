"""Render the original FHC regional figures with a shorter model list and labeled bars."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
from pcnumu.core import data, report, style
from pcnumu.eval import compare

MODELS = (
    "r05", "r06", "r07", "r08", "r08-50ep", "r09", "cosFG", "cosFG-50ep", "B2n",
    "flat-ext", "flat-ext-ES", "flat-ext-s1none", "flat-ext-s1none-ES",
)
SAMPLES = ("1", "2", "3", "23")
PLOTS = (
    ("Resolution", "resolution"), ("Bias", "bias"), ("Ellipse fraction", "ellipse"),
    ("Migration rate", "migration_rate"), ("Contamination", "contamination"),
    ("Feed-down 1–3 GeV", "migration_contribution_reco1-3"),
    ("Feed-down 1–4 GeV", "migration_contribution_reco1-4"),
)


def labeled_grouped(s, out, name, title, ylabel, series, zero):
    # Preserve the original model-first grouping and color per energy range.
    models = s["models"]
    fig, ax = style.figure(size=(1.78 * len(models) + 0.7, 6.8), layout="constrained")
    style.header(ax, title, f"FHC · {compare.sample_label(s['sample'])}")
    x = np.arange(len(models))
    width = 0.84 / len(series)
    annotations = []
    for index, (label, values) in enumerate(series):
        assert np.isfinite(values).all()
        position = x + (index - (len(series) - 1) / 2) * width
        value, lo, hi = values.T
        bars = ax.bar(position, value, width=width, color=style.BARS[index],
                      edgecolor=style.INK, linewidth=0.85, label=label, zorder=2)
        assert [bar.get_height() for bar in bars] == value.tolist()
        ax.vlines(position, lo, hi, color=style.INK, lw=1, zorder=3)
        for tip in (lo, hi):
            ax.hlines(tip, position - 0.02, position + 0.02, color=style.INK, lw=1, zorder=3)
        for xi, v, low, high in zip(position, value, lo, hi):
            sign = 1 if v >= 0 else -1
            text = (f"{v:+.2f}" if zero else f"{v:.2f}").replace("-", "−")
            end = max(v, high) if sign > 0 else min(v, low)
            ann = ax.annotate(text, (xi, end), xytext=(0, 4 * sign), textcoords="offset points",
                              ha="center", va="bottom" if sign > 0 else "top",
                              fontsize=8.5, annotation_clip=False)
            annotations.append(ann)
    if zero:
        ax.axhline(0, color=style.INK, lw=1, zorder=3)
    ax.set_xticks(x, models)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlabel("Model", loc="right")
    ax.set_ylabel(ylabel, loc="top")
    ax.set_ylim(*compare.limits([series], zero))
    legend = ax.legend(loc="upper right", fontsize=11)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ann.get_window_extent(renderer) for ann in annotations]
    assert len(boxes) == len(models) * len(series)
    for i, box in enumerate(boxes):
        bounds = ax.bbox
        assert bounds.x0 <= box.x0 <= box.x1 <= bounds.x1 and bounds.y0 <= box.y0 <= box.y1 <= bounds.y1
        assert not box.overlaps(legend.get_window_extent(renderer))
        assert not any(box.overlaps(other) for other in boxes[i+1:])
    style.save(fig, out, name, caption=(
        f"{title} for FHC {compare.sample_label(s['sample'])} test events, unoscillated with unit weights. "
        "Energy windows and event counts are in the legend. Labels are percentages to two decimal places. "
        "Error bars show the central 68% interval from 500 test-event bootstrap draws for each fixed checkpoint."
    ))


def render_summary(root, s):
    models = s["models"]
    sample = s["sample"]
    style.use()
    # Retain the original step-line plot. Pair the house colors with an alternate
    # house line style for any traces beyond the predefined series.
    initial = list(style.SERIES)
    extra_count = max(0, len(models) - len(initial))
    extra = [{**spec, "ls": "--" if spec["ls"] == ":" else ":"} for spec in initial[:extra_count]]
    style.SERIES = initial + extra
    out = root / "fhc" / f"s{sample}"
    out.mkdir(parents=True)
    (out / "plot_data.json").write_text(json.dumps(s, indent=1, allow_nan=False) + "\n")
    cuts = s["cuts"]
    sections = [f"# FHC {compare.sample_label(sample)} regional values", "",
                "Values are percent. Brackets give central 68% intervals from 500 test-event resamples.", ""]
    for name, title, ylabel, metric, windows, count, zero in compare.plot_specs(cuts):
        series = compare.series(s, metric, windows, count)
        if name in ("resolution", "bias", "ellipse"):
            labeled_grouped(s, out, name, title, ylabel, series, zero)
        else:
            compare.grouped(s, out, name, title, ylabel, series, compare.limits([series], zero), zero)
        header = ["Model"] + [f"{compare.txt(w)} GeV (N={compare.get(s, s['reference_model'], count, w)['value']:,})"
                              for w in windows]
        rows = [[model] + [compare.cell(compare.get(s, model, metric, w)) for w in windows] for model in models]
        sections.extend([f"## {title}", "", report.table(header, rows), ""])
    compare.contamination_figure(s, out)
    loaded = [(out, s, None)]
    compare.contribution_block_figure(s, out, compare.contribution_block_ylim(loaded))
    for src in cuts["migration_sources"]:
        sk = compare.rg.wkey(src)
        windows = [compare.rg.wkey(w) for w in compare.rg.reco_bin_windows(cuts)]
        header = ["Reco bin (GeV)", *models]
        rows = [[bk] + [
            f"{compare.binned_cell(s['results'][model][compare.rg.vkey('contam', 'osc', sk, bk)])} "
            f"({compare.binned_cell(s['results'][model][compare.rg.vkey('contam', 'unosc', sk, bk)])})"
            for model in models
        ] for bk in windows]
        sections.extend([f"## Contamination from true {compare.txt(src)} GeV", "",
                         "Oscillated percentage [interval] first, with the unoscillated value in parentheses.",
                         "", report.table(header, rows), ""])
    (out / "comparison.md").write_text("\n".join(sections))
    print(f"Rendered grouped FHC {compare.sample_label(sample)}", flush=True)
    return s["test_fingerprint"]


def render_sample(root, source, sample, models):
    raw = source.read_bytes()
    s = json.loads(raw)
    assert s["sample"] == sample and s["horn"] == "fhc" and set(models) <= set(s["models"])
    s.update(models=list(models), results={model: s["results"][model] for model in models},
             input_models=[model for model in s["input_models"] if model["label"] in models],
             expanded_source=dict(path=str(source), sha256=hashlib.sha256(raw).hexdigest()))
    return render_summary(root, s), s["expanded_source"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", action="append", default=[], choices=MODELS)
    args = parser.parse_args()
    if "r08-50ep" in args.exclude:
        parser.error("r08-50ep supplies the reference counts for this study")
    models = tuple(model for model in MODELS if model not in args.exclude)
    source = args.source.resolve()
    out = args.out.resolve()
    if out.exists():
        sys.exit(f"Refusing to overwrite {out}")
    input_files = [source / "fhc" / f"s{sample}" / "plot_data.json" for sample in SAMPLES]
    assert all(path.is_file() for path in input_files)
    out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        listing = list(pool.map(render_sample, [out] * len(SAMPLES), input_files, SAMPLES, [models] * len(SAMPLES)))
    assert len({fp for fp, _ in listing}) == 1
    settings = dict(
        script=str(HERE), code=data.code_version(), code_sha256=data.code_hashes(str(HERE), compare.__file__),
        command=shlex.join([sys.executable, "-B", "-I", "-u"] + sys.argv),
        test_fingerprint=listing[0][0], models=models, source_summaries=[entry for _, entry in listing],
    )
    (out / "provenance.json").write_text(json.dumps(settings, indent=2) + "\n")
    readme = [
        "# FHC regional comparison, grouped by model", "",
        f"{len(models)} model and checkpoint variants, including B2n, both R12 flattening recipes, and both "
        "early-stop replays. Resolution, bias and ellipse fraction show their values to two decimal places. "
        "The model order is shared across the figures.", "",
        "| Sample | " + " | ".join(label for label, _ in PLOTS) + " | Values |",
        "|---|" + "---|" * (len(PLOTS) + 1),
    ]
    for sample in SAMPLES:
        path = f"fhc/s{sample}"
        links = [f"[PNG]({path}/{name}.png) · [PDF]({path}/{name}.pdf)" for _, name in PLOTS]
        readme.append("| " + " | ".join([compare.sample_label(sample), *links, f"[Table]({path}/comparison.md)"]) + " |")
    readme.extend(["", "The figures use the same FHC test set, regional cuts, and 500 test-event "
                   "bootstrap draws as the source comparison. The error bars describe test-event uncertainty "
                   "for fixed checkpoints.", "", f"{compare.CAVEAT} The truth population is unverified.", "",
                   "The full-precision values are in each sample’s plot_data.json. Source hashes and the render "
                   "command are recorded in [provenance.json](provenance.json).", ""])
    (out / "README.md").write_text("\n".join(readme))


if __name__ == "__main__":
    main()
