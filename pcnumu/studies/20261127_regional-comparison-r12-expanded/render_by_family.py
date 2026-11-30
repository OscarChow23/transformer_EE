"""Compare seed-one configurations in three separate FHC regional figure sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shlex
import sys

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[3])]
import build
import render_grouped as grouped
from score_family_missing import MISSING
from pcnumu.core import data, report
from pcnumu.eval import compare, scorecard

# Each pair is the chart label and the label in the cached regional results or new scorecards.
GROUPS = {
    "r12": (
        ("B2n P6.25 a0.5", "B2n-lin-P6.25"),
        ("B2n P12.5 a0.5", "B2n-lin-P12.5"),
        ("B2n P25 a0.5", "B2n P25 a0.5"),
        ("B2n P12.5 a0.9", "B2n P12.5 a0.9"),
        ("flat-ext", "flat-ext"), ("flat-ext-ES", "flat-ext-ES"),
        ("flat-ext-s1none", "flat-ext-s1none"), ("flat-ext-s1none-ES", "flat-ext-s1none-ES"),
    ),
    "r11": tuple((label, label) for label in ("r08-50ep", "A", "A-flat8", "B2n", "Ccap10")),
    "r10": tuple((label, label) for label in (
        "cosBlue", "cosBlue-50ep", "cosRed", "cosRed-50ep", "cosFG", "cosFG-50ep",
    )),
}
REFERENCES = dict(r12="flat-ext", r11="r08-50ep", r10="cosFG-50ep")
SAMPLES = ("1", "2", "3", "23")


def read_cached(source):
    cached = {}
    for sample in SAMPLES:
        path = source / "fhc" / f"s{sample}" / "plot_data.json"
        raw = path.read_bytes()
        s = json.loads(raw)
        assert s["horn"] == "fhc" and s["sample"] == sample
        cached[sample] = (s, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
    assert len({s["test_fingerprint"] for s, _ in cached.values()}) == 1
    return cached


def checkpoint_info(model):
    path = model["scorecard"]
    assert data.sha256_file(path) == model["scorecard_sha256"]
    card = json.loads(Path(path).read_text())
    assert card["model_dir"] == model["model_dir"]
    training = card["training"]
    assert model["seed"] == 1
    rule = training.get("pick", {}).get("rule", "early-stopped best")
    return dict(model, epoch=training["best_epoch"], rule=rule,
                fingerprint=card["test_set"]["fingerprint_sha256"])


def plot_one(out, family, bundle, ref, missing, sample):
    base, source_info = bundle
    pairs = GROUPS[family]
    labels = tuple(label for label, _ in pairs)
    cached_models = {model["label"]: model for model in base["input_models"]}
    results = {label: base["results"][key] for label, key in pairs if key in cached_models}
    records = {label: dict(cached_models[key], label=label) for label, key in pairs if key in cached_models}
    if missing:
        s = dict(base, provenance=dict(
            test_fingerprint_sha256=base["test_fingerprint"], dataset=base["dataset"],
        ))
        s = build.calculate(sample, (s, results, records, [source_info]), ref, missing,
                            order=labels, reference=REFERENCES[family])
    else:
        s = dict(base, results=results, input_models=[records[label] for label in labels],
                 models=list(labels), reference_model=REFERENCES[family])
    s["expanded_source"] = source_info
    s["family"] = family
    s["input_models"] = [checkpoint_info(model) for model in s["input_models"]]
    assert all(model["fingerprint"] == base["test_fingerprint"] for model in s["input_models"])
    assert s["bootstrap"]["n_boot"] == 500
    grouped.render_summary(out / family, s)
    print(f"{family.upper()} · {compare.sample_label(sample)} complete", flush=True)
    return family, sample, s["input_models"]


def write_family_index(out, family, records):
    rows = [f"# {family.upper()} FHC regional comparison", "",
            f"{len(records)} model and checkpoint variants evaluated on the same FHC test set. Repeated "
            "configurations use seed 1. Resolution, signed bias and ellipse fraction are labeled to two "
            "decimal places. Early-stop replays are identified separately from trained runs.", "",
            "| Sample | " + " | ".join(label for label, _ in grouped.PLOTS) + " | Values |",
            "|---|" + "---|" * (len(grouped.PLOTS) + 1)]
    for sample in SAMPLES:
        folder = f"fhc/s{sample}"
        figures = [f"[PNG]({folder}/{name}.png) · [PDF]({folder}/{name}.pdf)" for _, name in grouped.PLOTS]
        rows.append("| " + " | ".join([compare.sample_label(sample), *figures,
                                     f"[Table]({folder}/comparison.md)"]) + " |")
    rows.extend(["", "## Checkpoints", ""])
    rows.extend(report.table(["Label", "Trial", "Seed", "Epoch (zero-based)", "Validation rule"],
                             [[m["label"], m["trial"], m["seed"], m["epoch"], m["rule"]] for m in records]))
    rows.extend(["", "Error bars show finite-test-event uncertainty from 500 bootstrap resamples.", "",
                 f"{compare.CAVEAT} The truth population is unverified.", ""])
    (out / family / "README.md").write_text("\n".join(rows))


def finish_scorecard_outputs(model, ref):
    card = model["scorecard"]
    out = Path(model["scorecard_path"]).parent
    prediction = model["pred_all"]
    targets = model["cfg"]["target"]
    training = card["training"]
    losses, _ = data.parse_losses(Path(card["run_dir"]) / "train.log")
    report.write_json(out / "peak_metrics.json", scorecard.build_peak(
        ref["smp"], ref["true"], prediction, ref["fp"], model["model_dir"],
    ))
    (out / "scorecard.md").write_text(scorecard.render_md(card, targets))
    compare.style.use()
    rule = training.get("pick", {}).get("rule", "best checkpoint")
    scorecard.plot_losses(losses, training["best_epoch"], training["best_validation_loss"], out, rule)
    scorecard.plot_errmaps(ref["smp"], ref["true"], prediction, targets, out)
    scorecard.plot_ellipses(ref["smp"], ref["true"], prediction, targets, card["ellipse"], out)


def render_family(out, family, cached):
    if (out / family).exists():
        sys.exit(f"Figure output already exists under {out / family}")
    fingerprint = cached["1"][0]["test_fingerprint"]
    new_models = []
    for label, trial, _, _ in MISSING:
        if not trial.startswith(family + "/"):
            continue
        path = out / "scorecards" / Path(trial).name / "scorecard.json"
        digest = path.with_suffix(".sha256").read_text().split()[0]
        assert data.sha256_file(path) == digest
        card = json.loads(path.read_text())
        assert card["test_set"]["fingerprint_sha256"] == fingerprint
        new_models.append(dict(label=label, trial=trial, scorecard_path=str(path), scorecard_sha256=digest,
                               scorecard=card, model_dir=card["model_dir"]))
    if new_models:
        ref, ids = compare.load_all(new_models, "123")
        assert ref["fp"] == fingerprint
        for model in new_models:
            finish_scorecard_outputs(model, ref)
    else:
        ref, ids = None, None
    with ProcessPoolExecutor(max_workers=3) as pool:
        work = [pool.submit(plot_one, out, family, cached[sample], ref, new_models, sample)
                for sample in SAMPLES]
        records = None
        for task in as_completed(work):
            _, _, current = task.result()
            if records is not None:
                assert current == records
            records = current
    write_family_index(out, family, records)
    provenance = dict(
        script=str(HERE), code=data.code_version(),
        code_sha256=data.code_hashes(str(HERE), build.__file__, grouped.__file__, compare.__file__),
        command=shlex.join([sys.executable, "-B", "-I", "-u"] + sys.argv),
        test_fingerprint=fingerprint, id_scan=ids,
        expanded_sources=[entry for _, entry in cached.values()], models=records,
    )
    report.write_json(out / family / "provenance.json", provenance, sidecar=True)
    print(f"{family.upper()} index ready", flush=True)


def finalize(out):
    score_path = out / "scoring.json"
    assert len(json.loads(score_path.read_text())["cards"]) == len(MISSING)
    manifests = []
    fingerprint = None
    for family in GROUPS:
        path = out / family / "provenance.json"
        doc = json.loads(path.read_text())
        if fingerprint is None:
            fingerprint = doc["test_fingerprint"]
        assert doc["test_fingerprint"] == fingerprint
        manifests.append(dict(family=family, path=str(path), sha256=data.sha256_file(path)))
    provenance = dict(test_fingerprint=fingerprint, families=manifests,
                      scoring=dict(path=str(score_path), sha256=data.sha256_file(score_path)))
    report.write_json(out / "provenance.json", provenance, sidecar=True)
    index = [
        "# FHC regional comparisons by run family", "",
        "- [R12 · 6 trainings and 2 early-stop replays](r12/README.md)",
        "- [R11 · 5 configurations](r11/README.md)",
        "- [R10 · 6 configurations](r10/README.md)", "",
        "Each family has S1, S2, S3, and pooled S2+S3 views. The models are grouped on the x-axis. "
        "Resolution, signed bias, and ellipse-fraction bars have numeric labels. Each distinct run is shown "
        "using seed 1.", "",
        "Four fixed-length runs were evaluated at the same smoothed-validation checkpoint rule used "
        "in the earlier comparisons. Blue and Red early-stopped runs used their saved best checkpoints.", "",
        "[Six new scorecards and their checkpoints](scoring.json) · [Figure provenance](provenance.json)", "",
    ]
    (out / "README.md").write_text("\n".join(index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    steps = parser.add_mutually_exclusive_group(required=True)
    steps.add_argument("--family", choices=tuple(GROUPS))
    steps.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.finalize:
        if (out / "README.md").exists():
            sys.exit(f"The completed figure index already exists under {out}")
        finalize(out)
    else:
        render_family(out, args.family, read_cached(args.source.resolve()))


if __name__ == "__main__":
    main()
