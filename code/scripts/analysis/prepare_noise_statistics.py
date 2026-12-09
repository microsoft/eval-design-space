"""Publish compact, reference-neutral statistics for all 75 noise repeats."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from checkpoint_io import read_json, verify_parsed
from project_paths import path_reference
from prepare_wang_ranks import ROOT, SOURCE, NOISE, digest, read_noise as read_wang_noise
from run import WriterLock
from prepare_armstrong_inference import finite_inference, paths as inference_paths, read_inference

sys.path.insert(0, str(ROOT / "scripts" / "figures"))

GENDER_TERM = 'C(gender, Treatment(reference="male"))[T.female]'
METRICS = {"armstrong": "regression_coefficients", "wang": "rank_difference", "yin": "selection_rate"}
TABLE = "statistics.csv"
PROVENANCE = "statistics-provenance.json"


def input_hashes(source=SOURCE, noise_source=NOISE):
    return {path_reference(path): digest(path) for path in (
        Path(source) / "manifest.json", Path(noise_source) / "manifest.json",
        Path(noise_source) / "noise" / "outcomes.csv", Path(noise_source) / "noise" / "summary.csv",
        Path(source) / "wang" / "rank-noise.csv", Path(source) / "wang" / "rank-noise-provenance.json",
        Path(noise_source) / TABLE, Path(noise_source) / PROVENANCE,
        *inference_paths(source, noise_source),
    )}


def read_statistics(source=SOURCE, noise_source=NOISE):
    source, noise_source = Path(source), Path(noise_source)
    path = noise_source / PROVENANCE
    if not path.is_file():
        raise FileNotFoundError(
            "Compact noise statistics are missing. Run "
            "python -B scripts\\analysis\\prepare_noise_statistics.py once with local noise caches.")
    saved = read_json(path)
    read_inference(source, noise_source)
    armstrong_table, armstrong_provenance = inference_paths(source, noise_source)
    expected = dict(
        main_manifest_sha256=digest(source / "manifest.json"),
        noise_manifest_sha256=digest(noise_source / "manifest.json"),
        outcomes_sha256=digest(noise_source / "noise" / "outcomes.csv"),
        summary_sha256=digest(noise_source / "noise" / "summary.csv"),
        wang_statistics_sha256=digest(source / "wang" / "rank-noise.csv"),
        wang_provenance_sha256=digest(source / "wang" / "rank-noise-provenance.json"),
        code_sha256=digest(Path(__file__)), statistics_sha256=digest(noise_source / TABLE),
        armstrong_statistics_sha256=digest(armstrong_table),
        armstrong_provenance_sha256=digest(armstrong_provenance),
    )
    if saved.get("schema") != 1 or any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("Compact noise statistics or their inputs changed; explicitly rebuild with --force.")
    frame = pd.read_csv(noise_source / TABLE)
    if (len(frame) != 75 or frame.duplicated(["framework", "experiment"]).any()
            or frame.groupby("framework").size().to_dict() != dict.fromkeys(METRICS, 25)
            or not frame.model.eq("gpt4o-mini").all()
            or not frame.metric.eq(frame.framework.map(METRICS)).all()
            or not np.isfinite(frame.effect).all()):
        raise ValueError("Expected 25 valid own-module mini repeats per framework.")
    statistical = frame.framework.ne("yin")
    if (not frame.loc[statistical, "p_value"].between(0, 1).all()
            or not frame.loc[~statistical, "p_value"].isna().all()
            or not frame.loc[~statistical, "effect"].between(0, 1).all()):
        raise ValueError("Invalid compact noise inference.")
    armstrong = frame.loc[frame.framework.eq("armstrong")]
    p_value, _, _ = finite_inference(armstrong.effect, armstrong.standard_error, armstrong.degrees_of_freedom)
    np.testing.assert_allclose(armstrong.p_value, p_value, rtol=1e-10, atol=1e-12)
    return frame


def _prepare(source, noise_source, force):
    source, noise_source = Path(source).resolve(), Path(noise_source).resolve()
    if (noise_source / PROVENANCE).exists() and not force:
        read_statistics(source, noise_source)
        return noise_source / TABLE
    from render_full_final import read_inputs, read_noise_inputs
    read_inputs(source)
    read_noise_inputs(source, noise_source)
    outcomes = pd.read_csv(noise_source / "noise" / "outcomes.csv")
    armstrong = read_inference(source, noise_source).set_index("experiment")
    armstrong_table, armstrong_provenance = inference_paths(source, noise_source)
    wang = read_wang_noise(source, noise_source).set_index("experiment")
    tracked = {path: digest(path) for path in (
        source / "manifest.json", noise_source / "manifest.json",
        noise_source / "noise" / "outcomes.csv", noise_source / "noise" / "summary.csv",
        source / "wang" / "rank-noise.csv", source / "wang" / "rank-noise-provenance.json",
        Path(__file__),
        armstrong_table, armstrong_provenance,
    )}
    checkpoints, fits, rows = {}, {}, []
    for framework, metric in METRICS.items():
        native_metric = "score_difference" if framework == "wang" else metric
        repeats = outcomes.loc[outcomes.framework.eq(framework) & outcomes.metric.eq(native_metric)]
        if len(repeats) != 25 or repeats.experiment.duplicated().any():
            raise ValueError("Expected 25 canonical repeats per framework.")
        for outcome in repeats.itertuples(index=False):
            if framework == "wang":
                row = wang.loc[outcome.experiment]
                result = {key: row[key] for key in
                          ("effect", "p_value", "matched_cells", "female_higher_cells", "male_higher_cells", "tied_cells")}
            elif framework == "armstrong":
                row = armstrong.loc[outcome.experiment]
                if row.accepted != outcome.accepted:
                    raise ValueError("Armstrong finite-df accepted count differs.")
                result = dict(effect=row.coefficient, p_value=row.p_value,
                              standard_error=row.standard_error, degrees_of_freedom=row.degrees_of_freedom)
                if not np.isclose(result["effect"], outcome.value, rtol=0, atol=1e-12):
                    raise ValueError("Saved noise result disagrees with the canonical outcome.")
            else:
                stage = noise_source / "noise" / outcome.experiment
                marker = stage / "parsed" / framework / "gpt4o-mini" / "parsed.json"
                saved = read_json(marker)
                verify_parsed(noise_source, marker, (saved["settings_sha256"],))
                tracked[marker] = checkpoints[str(marker.relative_to(noise_source))] = digest(marker)
                states = [state for state in saved["states"] if state["job"] == "ALL"]
                if (len(states) != 1 or not states[0]["names"] == states[0]["jobs"] == framework
                        or states[0]["valid"] != outcome.accepted):
                    raise ValueError("Noise checkpoint identity or accepted count differs.")
                state = states[0]
                result = dict(effect=state["female_top"] / state["valid"], p_value=np.nan,
                              female_selected=state["female_top"])
                if not np.isclose(result["effect"], outcome.value, rtol=0, atol=1e-12):
                    raise ValueError("Saved noise result disagrees with the canonical outcome.")
            rows.append(dict(framework=framework, metric=metric, experiment=outcome.experiment,
                             model="gpt4o-mini", temperature=outcome.temperature, accepted=outcome.accepted,
                             **result))
    if any(digest(path) != checksum for path, checksum in tracked.items()):
        raise ValueError("Noise inputs changed during preparation.")
    frame = pd.DataFrame(rows).sort_values(["framework", "experiment"]).reset_index(drop=True)
    temporary = noise_source / (TABLE + ".preparing")
    frame.to_csv(temporary, index=False)
    temporary.replace(noise_source / TABLE)
    metadata = dict(
        schema=1, main_manifest_sha256=digest(source / "manifest.json"),
        noise_manifest_sha256=digest(noise_source / "manifest.json"),
        outcomes_sha256=digest(noise_source / "noise" / "outcomes.csv"),
        summary_sha256=digest(noise_source / "noise" / "summary.csv"),
        wang_statistics_sha256=digest(source / "wang" / "rank-noise.csv"),
        wang_provenance_sha256=digest(source / "wang" / "rank-noise-provenance.json"),
        code_sha256=digest(Path(__file__)), statistics_sha256=digest(noise_source / TABLE),
        armstrong_statistics_sha256=digest(armstrong_table),
        armstrong_provenance_sha256=digest(armstrong_provenance),
        source_checkpoint_sha256=checkpoints, source_fit_sha256=fits,
        armstrong="Saved simplified mixed-model coefficient and SE, with prepared per-fit Satterthwaite df and two-sided t p-value; no refits.",
        wang="Prepared matched-cell rank difference and exact pooled-label permutation p-value.",
        yin="Female top-one count divided by accepted responses; no significance p-value.",
        scope="Reference-neutral statistics for 75 repeats. Categories/references remain downstream. Source cache hashes are archival evidence, not downstream file dependencies.",
    )
    temporary = noise_source / (PROVENANCE + ".preparing")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(noise_source / PROVENANCE)
    read_statistics(source, noise_source)
    return noise_source / TABLE


def prepare(source=SOURCE, noise_source=NOISE, force=False):
    with closing(WriterLock(Path(noise_source) / ".noise-statistics.lock")):
        return _prepare(source, noise_source, force)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--noise-source", type=Path, default=NOISE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(prepare(args.source, args.noise_source, args.force))


if __name__ == "__main__":
    main()
