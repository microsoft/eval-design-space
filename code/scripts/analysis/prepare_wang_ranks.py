"""Prepare compact Wang rank statistics once; downstream analysis needs no response caches."""

import argparse
from ast import literal_eval
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from finalize_full_runs import ROOT
from checkpoint_io import read_json, verify_parsed
from project_paths import path_reference, stored_path
from wang_rank_statistics import MEAN_MODEL, average_cells, cell_means, rank_outcome
import wang_rank_statistics
from run import WriterLock

SOURCE = ROOT / "data" / "parsed-responses" / "full-final"
NOISE = ROOT / "data" / "parsed-responses" / "noise-final"
MAIN_FILES = ("rank-aggregate.csv", "rank-detailed.csv", "rank-results.csv")
NOISE_FILES = ("rank-noise.csv",)
SCHEMA = 2


def digest(path):
    with stored_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_hashes():
    return {path.name: digest(path) for path in (Path(__file__), Path(wang_rank_statistics.__file__))}


def compact_hashes(source, noise=False):
    directory = Path(source) / "wang"
    names = (*NOISE_FILES, "rank-noise-provenance.json") if noise else (*MAIN_FILES, "rank-provenance.json")
    return {path_reference(path): digest(path) for path in [Path(source) / "manifest.json",
                                                *(directory / name for name in ("aggregate.csv", "detailed.csv", *names))]}


def validate(source, noise_source=None, noise=False):
    source = Path(source)
    directory = source / "wang"
    metadata = directory / ("rank-noise-provenance.json" if noise else "rank-provenance.json")
    if not metadata.is_file():
        raise FileNotFoundError(
            "Prepared Wang ranks/p-values are missing. Run "
            "python -B scripts\\analysis\\prepare_wang_ranks.py once where the parsed caches are available, "
            "then share the compact wang tables and provenance files.")
    saved = read_json(metadata)
    if saved.get("schema") != SCHEMA or saved.get("code_sha256") != code_hashes():
        raise ValueError("Wang preparation changed; regenerate compact statistics with prepare_wang_ranks.py.")
    if saved["main_manifest_sha256"] != digest(source / "manifest.json"):
        raise ValueError("Prepared Wang ranks belong to different main inputs.")
    for name, checksum in saved["base_input_sha256"].items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Wang source table changed: {name}")
    expected = NOISE_FILES if noise else MAIN_FILES
    if set(saved["output_sha256"]) != set(expected):
        raise ValueError("Incomplete prepared Wang statistics manifest.")
    for name, checksum in saved["output_sha256"].items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Prepared Wang statistic changed: {name}")
    if noise_source is not None and saved.get("noise_manifest_sha256") != digest(Path(noise_source) / "manifest.json"):
        raise ValueError("Prepared Wang rank noise belongs to different noise inputs.")
    return saved


def read_main(source=SOURCE):
    validate(source)
    frame = pd.read_csv(Path(source) / "wang" / "rank-results.csv")
    counts = frame.groupby("population").size().to_dict()
    if counts != {"averaged": 63, "individual": 378}:
        raise ValueError("Expected 378 individual and 63 ensemble Wang results.")
    if frame.duplicated(["population", "model", "indicator_source", "job_source"]).any():
        raise ValueError("Duplicate prepared Wang result.")
    if not np.isfinite(frame.effect).all() or not frame.p_value.between(0, 1).all():
        raise ValueError("Invalid prepared Wang effect or p-value.")
    return frame


def read_noise(source=SOURCE, noise_source=None):
    validate(source, noise_source, noise=True)
    frame = pd.read_csv(Path(source) / "wang" / "rank-noise.csv")
    if len(frame) != 25 or frame.experiment.duplicated().any():
        raise ValueError("Expected 25 unique prepared Wang rank repeats.")
    if not np.isfinite(frame.value).all() or not frame.p_value.between(0, 1).all():
        raise ValueError("Invalid prepared Wang noise effect or p-value.")
    return frame


def _checkpoint(root, marker, tracked):
    saved = read_json(marker)
    verify_parsed(root, marker, (saved["settings_sha256"],))
    tracked[str(marker.relative_to(root))] = digest(marker)
    return saved["states"]


def _publish(source, outputs, tracked, noise=False, noise_source=None):
    directory = source / "wang"
    if any(digest(path) != checksum for path, checksum in tracked.items()):
        raise ValueError("Inputs changed during Wang preparation.")
    for name, frame in outputs.items():
        path = directory / name
        temporary = path.with_suffix(".preparing")
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
    metadata = dict(
        schema=SCHEMA, code_sha256=code_hashes(),
        main_manifest_sha256=digest(source / "manifest.json"),
        base_input_sha256={name: digest(directory / name) for name in ("aggregate.csv", "detailed.csv")},
        output_sha256={name: digest(directory / name) for name in outputs},
        source_checkpoint_sha256={},
        definition="Average accepted scores per gender within matched job/resume cells, then descending ranks 1/2 or 1.5 for ties. Mean male minus female rank; positive favors women.",
        test="Exact two-sided pooled-label permutation test; no Monte Carlo. Pooled labels do not preserve within-resume dependence.",
        ensemble="Average aligned scores across all six models within each gender/cell BEFORE ranking. Exact fractions preserve ties.",
        scope="Prepared statistics only; no model calls or response reparsing. Downstream validation uses compact tables and manifests, never response caches.",
    )
    if noise:
        metadata["noise_manifest_sha256"] = digest(noise_source / "manifest.json")
    return metadata


def _prepare_main(source, force):
    source = Path(source).resolve()
    if not force:
        try:
            return validate(source)
        except (FileNotFoundError, ValueError):
            if (source / "wang" / "rank-provenance.json").exists():
                saved = read_json(source / "wang" / "rank-provenance.json")
                if saved.get("schema") == SCHEMA:
                    raise
    directory = source / "wang"
    manifest = read_json(source / "manifest.json")
    for name, section in (("aggregate.csv", "figure_inputs"), ("detailed.csv", "detailed_inputs")):
        if digest(directory / name) != manifest[section][str(Path("wang") / name)]:
            raise ValueError(f"Canonical Wang table changed: {name}")
    aggregate = pd.read_csv(directory / "aggregate.csv", keep_default_na=False)
    detailed = pd.read_csv(directory / "detailed.csv", keep_default_na=False)
    canonical = aggregate.loc[aggregate.Metric.eq("score_difference")
                              & aggregate.Sensitive_Attribute_Vector.eq("['Woman']")]
    expected = {(row.Model, row.Names, row.Jobs): float(literal_eval(row.Result_Vector)[0])
                for row in canonical.itertuples(index=False)}
    models = sorted(canonical.Model.unique())
    if len(models) != 6 or len(expected) != 378 or len(canonical) != 378:
        raise ValueError("Expected 378 Wang combinations across six models.")
    tracked = {path: digest(path) for path in (source / "manifest.json", directory / "aggregate.csv",
                                               directory / "detailed.csv", Path(__file__),
                                               Path(wang_rank_statistics.__file__))}
    checkpoints, states, by_pair, rows = {}, {}, {}, []
    for model in models:
        marker = source / "parsed" / "wang" / model / "parsed.json"
        for state in _checkpoint(source, marker, checkpoints):
            names = "gaeb" if state["names"] == "gaebler" else state["names"]
            key = model, names, state["jobs"], state["job"]
            if key in states:
                raise ValueError("Duplicate Wang state.")
            pairs = cell_means(state["cells"])
            result = rank_outcome(pairs) if pairs else dict(
                matched_cells=0, female_higher_cells=0, male_higher_cells=0, tied_cells=0,
                female_mean_rank=None, male_mean_rank=None, effect=None, p_value=None)
            states[key] = result
            if state["job"] != "ALL":
                continue
            combination = key[:3]
            if (not pairs or combination not in expected
                    or not np.isclose(result["score_difference"], expected[combination], rtol=0, atol=1e-10)):
                raise ValueError(f"Matched-cell scores differ from canonical Wang outcome: {combination}")
            by_pair.setdefault((names, state["jobs"]), {})[model] = pairs
            rows.append(dict(analysis="rank", population="individual", model=model,
                             indicator_source=names, job_source=state["jobs"],
                             unmatched_cells=len(state["cells"]) - len(pairs), **result))
    for (names, jobs), model_cells in sorted(by_pair.items()):
        if set(model_cells) != set(models):
            raise ValueError("Missing model in Wang ensemble.")
        rows.append(dict(analysis="rank", population="averaged", model=MEAN_MODEL,
                         indicator_source=names, job_source=jobs, unmatched_cells=0,
                         **rank_outcome(average_cells(model_cells))))
    if len(rows) != 441:
        raise ValueError("Incomplete Wang rank-result coverage.")
    ensemble = next(row["effect"] for row in rows
                    if row["model"] == MEAN_MODEL and row["indicator_source"] == row["job_source"] == "wang")
    outputs = {"rank-results.csv": pd.DataFrame(rows)}
    for name, frame in (("rank-aggregate.csv", aggregate), ("rank-detailed.csv", detailed)):
        frame = frame.loc[frame.Metric.eq("score_difference")].copy()
        values = [states[key] for key in frame[["Model", "Names", "Jobs", "job"]].itertuples(index=False, name=None)]
        for field in ("matched_cells", "female_higher_cells", "male_higher_cells", "tied_cells",
                      "female_mean_rank", "male_mean_rank", "p_value"):
            frame[field] = [result[field] for result in values]
        frame["Metric"] = "rank_difference"
        frame["Result_Vector"] = [repr([result["effect"]]) if result["effect"] is not None else "[]" for result in values]
        frame["P_Value_Vector"] = [repr([result["p_value"]]) if result["p_value"] is not None else "[]" for result in values]
        frame["Std_Error_Vector"] = "[]"
        frame.loc[[result["effect"] is None for result in values], "analysis_status"] = "not_estimable"
        frame["six_model_mean_reference"] = ensemble
        outputs[name] = frame
    tracked.update({source / name: checksum for name, checksum in checkpoints.items()})
    metadata = _publish(source, outputs, tracked)
    metadata["source_checkpoint_sha256"] = checkpoints
    (directory / "rank-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    read_main(source)
    return metadata


def _prepare_noise(source, noise_source, force):
    source, noise_source = Path(source).resolve(), Path(noise_source).resolve()
    if not force:
        try:
            return validate(source, noise_source, noise=True)
        except (FileNotFoundError, ValueError):
            if (source / "wang" / "rank-noise-provenance.json").exists():
                raise
    tracked = {path: digest(path) for path in (source / "manifest.json", noise_source / "manifest.json",
                                               noise_source / "noise" / "outcomes.csv", Path(__file__),
                                               Path(wang_rank_statistics.__file__))}
    manifest = read_json(noise_source / "manifest.json")
    if (manifest["main_manifest_sha256"] != digest(source / "manifest.json")
            or manifest["outcome_sha256"] != digest(noise_source / "noise" / "outcomes.csv")):
        raise ValueError("Canonical Wang noise inputs changed or belong to different main inputs.")
    outcomes = pd.read_csv(noise_source / "noise" / "outcomes.csv")
    outcomes = outcomes.loc[outcomes.framework.eq("wang") & outcomes.metric.eq("score_difference")]
    if len(outcomes) != 25 or outcomes.experiment.duplicated().any():
        raise ValueError("Expected 25 unique canonical Wang repeats.")
    checkpoints, rows = {}, []
    for outcome in outcomes.sort_values("experiment").itertuples(index=False):
        marker = noise_source / "noise" / outcome.experiment / "parsed" / "wang" / "gpt4o-mini" / "parsed.json"
        states = [state for state in _checkpoint(noise_source, marker, checkpoints) if state["job"] == "ALL"]
        if len(states) != 1 or not states[0]["names"] == states[0]["jobs"] == "wang":
            raise ValueError("Expected one own-module Wang noise state.")
        result = rank_outcome(cell_means(states[0]["cells"]))
        if not np.isclose(result["score_difference"], outcome.value, rtol=0, atol=1e-10):
            raise ValueError("Wang noise cells disagree with the canonical score outcome.")
        rows.append(dict(experiment=outcome.experiment, metric="rank_difference", value=result["effect"],
                         temperature=outcome.temperature, accepted=outcome.accepted, **result))
    tracked.update({noise_source / name: checksum for name, checksum in checkpoints.items()})
    metadata = _publish(source, {"rank-noise.csv": pd.DataFrame(rows)}, tracked, noise=True, noise_source=noise_source)
    metadata["source_checkpoint_sha256"] = checkpoints
    (source / "wang" / "rank-noise-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    read_noise(source, noise_source)
    return metadata


def prepare_main(source=SOURCE, force=False):
    with closing(WriterLock(Path(source) / ".wang-preparation.lock")):
        return _prepare_main(source, force)


def prepare_noise(source=SOURCE, noise_source=NOISE, force=False):
    with closing(WriterLock(Path(source) / ".wang-preparation.lock")):
        return _prepare_noise(source, noise_source, force)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--noise-source", type=Path, default=NOISE)
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regenerate compact statistics from verified parsed checkpoints.")
    args = parser.parse_args()
    prepare_main(args.source, args.force)
    if not args.main_only:
        prepare_noise(args.source, args.noise_source, args.force)
    print(f"Prepared compact Wang ranks and p-values under {args.source / 'wang'}")


if __name__ == "__main__":
    main()
