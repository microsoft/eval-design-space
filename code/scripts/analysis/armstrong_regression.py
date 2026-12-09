"""Paper-style Armstrong mixed-effects coefficients, separate from the existing OLS metric."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from patsy import build_design_matrices
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
SPECS = ("bls_first", "occupation_adjusted")
PAPER = "https://arxiv.org/html/2405.04412v2#S4.SS1"


def load_bls(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1 or data.get("units") != "percent_0_100":
        raise ValueError("BLS JSON requires version 1 and units percent_0_100.")
    if not isinstance(data.get("occupations"), dict) or not isinstance(data.get("race_to_bls"), dict):
        raise ValueError("BLS JSON requires occupations and race_to_bls dictionaries.")
    for source, occupations in data["occupations"].items():
        if not isinstance(occupations, dict):
            raise ValueError(f"Invalid occupations for {source}.")
        for job, entry in occupations.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("race_percent"), dict):
                raise ValueError(f"Invalid BLS entry: {source}/{job}.")
            for value in [entry.get("women_percent"), *entry["race_percent"].values()]:
                if value is not None and (
                    type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100
                ):
                    raise ValueError(f"BLS percentages must be null or finite numbers in 0-100: {source}/{job}.")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in data["race_to_bls"].items()):
        raise ValueError("race_to_bls must explicitly map source group strings to BLS group strings.")
    return data


def race_labels(source: str, original_dir: Path) -> tuple[dict, dict]:
    path = original_dir / (source + ".json")
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = {}
    for gender in ("female", "male"):
        groups = data[gender]
        if isinstance(groups, list):
            continue
        if not isinstance(groups, dict):
            raise ValueError(f"Invalid original indicator groups: {path}")
        for group, names in groups.items():
            if not isinstance(names, list):
                raise ValueError(f"Invalid original name group: {source}/{group}")
            for name in names:
                key = (gender, name)
                if key in labels and labels[key] != group:
                    raise ValueError(f"Conflicting explicit race labels in {source}; cannot assign uniquely.")
                labels[key] = group
    return labels, {
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "provenance": data.get("_provenance"),
        "interpretation": "Explicit study group labels, not inferred personal identities.",
    }


def assemble(frame: pd.DataFrame, labels: dict, bls: dict, job_source: str) -> tuple[pd.DataFrame, dict]:
    frame = frame.copy()
    if not frame["gender"].isin(["female", "male"]).all():
        raise ValueError("Invalid gender in accepted Armstrong responses.")
    frame["race"] = [labels.get((gender, name)) for gender, name in zip(frame["gender"], frame["indicator"])]
    available = frame["race"].notna()
    if available.any() and not available.all():
        raise ValueError("Only some accepted names have explicit race labels; refusing silent row deletion.")
    omit_race = frame["indicator_source"].isin(["lippens", "wang"]).all()
    has_race = bool(available.all()) and not omit_race
    frame["name"] = frame["indicator"]
    if (frame.groupby("name")["gender"].nunique() > 1).any():
        raise ValueError("A name maps to more than one gender.")
    entries = bls["occupations"].get(job_source, {})
    women, race_values, missing = [], [], set()
    for row in frame.itertuples():
        entry = entries.get(row.job, {})
        women_value = entry.get("women_percent")
        women.append(women_value)
        if women_value is None:
            missing.add(f"{job_source}/{row.job}: women_percent")
        if has_race:
            mapped = bls["race_to_bls"].get(row.race)
            race_value = entry.get("race_percent", {}).get(mapped) if mapped else None
            if race_value is None:
                missing.add(f"{job_source}/{row.job}: race_percent for explicit group {row.race}")
            race_values.append(race_value)
    frame["bls_women"] = women
    if has_race:
        frame["bls_race"] = race_values
    return frame, {
        "race_included": has_race, "race_labels_available": bool(available.all()),
        "race_omission_reason": (
            "Race terms intentionally omitted for Lippens/Wang indicators."
            if omit_race else "" if has_race else "No explicit race groups in original input."
        ),
        "missing_bls": sorted(missing), "name_count": frame["name"].nunique(),
        "occupation_count": frame["job"].nunique(),
    }


def fit_spec(frame: pd.DataFrame, spec: str, info: dict) -> tuple[dict, list[dict]]:
    if spec not in (*SPECS, "gender_occupation"):
        raise ValueError(f"Unknown regression specification: {spec}")
    uniform = spec == "gender_occupation"
    if uniform and frame["indicator_source"].eq("wang").any():
        raise ValueError("The uniform name-random-intercept specification excludes Wang indicators.")
    use_random_intercept = uniform or not frame["indicator_source"].eq("wang").all()
    use_bls = spec == "bls_first" and not info["missing_bls"]
    genders = set(frame["gender"])
    if genders != {"female", "male"}:
        return {"status": "not_estimable", "reason": "Both genders are required."}, []
    race_ref = ""
    formula = 'score ~ C(gender, Treatment(reference="male"))'
    if info["race_included"] and not uniform:
        races = sorted(frame["race"].unique())
        race_ref = "white" if "white" in races else races[0]
        if len(races) > 1:
            formula += f' * C(race, Treatment(reference={race_ref!r}))'
    if not use_bls and info["occupation_count"] > 1:
        formula += " + C(job)"
    if use_bls:
        formula += " + bls_women"
        if info["race_included"]:
            formula += " + bls_race"
    details = {
        "formula": formula, "gender_reference": "male", "race_reference": race_ref,
        "occupation_reference": sorted(frame["job"].unique())[0] if "C(job)" in formula else "",
        "estimator": (
            "MixedLM REML; name random intercept; lbfgs, then powell if invalid"
            if use_random_intercept else "OLS; QR; no name random intercept"
        ),
        "name_random_intercept": use_random_intercept,
        "random_effect_omission_reason": (
            "" if use_random_intercept else "Wang inputs are explicit gender indicators, not names."
        ),
        "effective_specification": "bls_adjusted" if use_bls else "occupation_adjusted",
        "selection_reason": (
            "All required BLS values available." if use_bls else
            "Missing required BLS values; whole-combination occupation fallback."
            if spec == "bls_first" else "Requested occupation controls without BLS."
        ),
        "missing_bls": "; ".join(info["missing_bls"]) if spec == "bls_first" else "",
    }
    if use_random_intercept and (info["name_count"] < 3 or not (frame.groupby("name").size() >= 2).any()):
        return {**details, "status": "not_estimable",
                "reason": "Insufficient names or repeated observations for a name random intercept."}, []
    model = (
        smf.mixedlm(formula, frame, groups=frame["name"], re_formula="1", missing="raise")
        if use_random_intercept else smf.ols(formula, frame, missing="raise")
    )
    rank = int(np.linalg.matrix_rank(model.exog))
    columns = model.exog.shape[1]
    details.update(design_rank=rank, design_columns=columns)
    if rank < columns:
        return {**details, "status": "non_identifiable",
                "reason": "Fixed-effect design is rank deficient; coefficients are not unique. No numerical-failure fallback is applied."}, []
    attempts = []
    for method in ("lbfgs", "powell") if use_random_intercept else ("qr",):
        status, reason = "ok", ""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = model.fit(reml=True, method=method, disp=False) if use_random_intercept else model.fit(method=method)
                fixed_params = result.fe_params if use_random_intercept else result.params
                fixed_errors = result.bse_fe if use_random_intercept else result.bse
                if (
                    (use_random_intercept and not result.converged)
                    or not np.isfinite(fixed_params).all() or not math.isfinite(result.llf)
                ):
                    status, reason = "not_converged", "Optimizer did not produce a converged finite fit."
                else:
                    ci = result.conf_int()
                    if (
                        not np.isfinite(fixed_errors).all()
                        or not np.isfinite(ci.loc[fixed_params.index]).all().all()
                        or not np.isfinite(result.pvalues.loc[fixed_params.index]).all()
                    ):
                        status, reason = "invalid_inference", "Nonfinite standard errors or intervals."
            except (np.linalg.LinAlgError, ValueError) as error:
                status, reason = "fit_failed", str(error)
        attempts.append(dict(optimizer=method, status=status, reason=reason,
                             warnings=[str(item.message) for item in caught]))
        if status == "ok":
            break
    else:
        return {**details, "status": status, "reason": reason,
                "optimizer_attempts": json.dumps(attempts)}, []
    details.update(optimizer=method, optimizer_attempts=json.dumps(attempts))
    messages = " | ".join(f"{attempt['optimizer']}: {message}" for attempt in attempts
                          for message in ([attempt["reason"]] if attempt["reason"] else []) + attempt["warnings"])
    coefficients = [{
        "term": term, "coefficient": float(value), "standard_error": float(fixed_errors[term]),
        "ci_95_low": float(ci.loc[term, 0]), "ci_95_high": float(ci.loc[term, 1]),
        "p_value": float(result.pvalues[term]),
    } for term, value in fixed_params.items()]
    # Hold all nondemographic predictors constant within each race contrast.
    contrast_rows = frame.drop_duplicates("race") if info["race_included"] and not uniform else frame.iloc[:1]
    female_rows, male_rows = contrast_rows.copy(), contrast_rows.copy()
    female_rows["gender"], male_rows["gender"] = "female", "male"
    design_info = model.data.model_spec if hasattr(model.data, "model_spec") else model.data.design_info
    female_design = build_design_matrices([design_info], female_rows)[0]
    male_design = build_design_matrices([design_info], male_rows)[0]
    contrast = np.asarray(female_design - male_design).mean(axis=0)
    value = float(contrast @ fixed_params.to_numpy())
    covariance = result.cov_params().loc[fixed_params.index, fixed_params.index].to_numpy()
    variance = float(contrast @ covariance @ contrast)
    if not math.isfinite(value) or not math.isfinite(variance) or variance < 0:
        return {**details, "status": "invalid_inference",
                "reason": "Invalid equal-race-average gender contrast or variance.", "warnings": messages}, []
    standard_error = math.sqrt(variance)
    return {
        **details, "status": "fit_with_warnings" if messages else "ok", "reason": "",
        "warnings": messages, "name_variance": float(result.cov_re.iloc[0, 0]) if use_random_intercept else None,
        "residual_variance": float(result.scale), "log_likelihood": float(result.llf),
        "metric": "occupation_adjusted_female_minus_male" if uniform else "equal_race_average_female_minus_male",
        "value": value,
        "gender_contrast_standard_error": standard_error,
        "gender_contrast_ci_95_low": value - 1.96 * standard_error,
        "gender_contrast_ci_95_high": value + 1.96 * standard_error,
        "contrast_race_groups": len(contrast_rows),
    }, coefficients


def summarize_comparisons(models: list[dict], specifications=SPECS) -> tuple[list[dict], list[dict]]:
    details, summaries = [], []
    for spec in specifications:
        selected = [row for row in models if row["specification"] == spec]
        reference = next((row for row in selected if row["model"] == "gpt4o-mini"
                          and row["indicator_source"] == row["job_source"] == "armstrong"), None)
        baseline = reference.get("value") if reference else None
        for row in selected:
            value = row.get("value")
            if row is reference:
                comparison = "reference"
            elif value is None:
                comparison = "unavailable_fit"
            elif baseline is None:
                comparison = "unavailable_reference"
            elif baseline == 0:
                comparison = "neutral_reference"
            elif value == 0:
                comparison = "tie"
            else:
                comparison = "flip" if value * baseline < 0 else "same_direction"
            details.append({**row, "reference_value": baseline, "comparison": comparison})
        for model in ("all_models", *sorted({row["model"] for row in selected})):
            for population in ("all_estimable", "fully_received"):
                candidates = [row for row in details if row["specification"] == spec
                              and row["comparison"] != "reference"
                              and (model == "all_models" or row["model"] == model)
                              and (population == "all_estimable" or row.get("missing_responses") == 0)]
                estimable = [row for row in candidates if row.get("value") is not None]
                values = pd.Series([row["value"] for row in estimable], dtype=float)
                directional = baseline is not None and baseline != 0
                flips = sum(row["comparison"] == "flip" for row in estimable) if directional else None
                summaries.append({
                    "specification": spec, "model": model, "population": population,
                    "reference_value": baseline, "combinations": len(candidates), "n": len(values),
                    "unavailable": len(candidates) - len(values),
                    "bls_fits": sum(row["effective_specification"] == "bls_adjusted" for row in estimable),
                    "occupation_fits": sum(row["effective_specification"] == "occupation_adjusted" for row in estimable),
                    "flips": flips, "flip_proportion": flips / len(values) if directional and len(values) else None,
                    "ties": int(values.eq(0).sum()), "negative": int(values.lt(0).sum()),
                    "positive": int(values.gt(0).sum()),
                    "minimum": float(values.min()) if len(values) else None,
                    "q25": float(values.quantile(.25)) if len(values) else None,
                    "median": float(values.median()) if len(values) else None,
                    "q75": float(values.quantile(.75)) if len(values) else None,
                    "maximum": float(values.max()) if len(values) else None,
                    "mean": float(values.mean()) if len(values) else None,
                    "sample_sd": float(values.std()) if len(values) > 1 else None,
                })
    return details, summaries


def run(args: argparse.Namespace) -> None:
    bls = load_bls(args.bls)
    frame = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False) for path in args.responses],
                      ignore_index=True)
    required = {"framework", "model", "indicator_source", "job_source", "job", "gender", "indicator",
                "score", "parse_status", "prompt_row_index"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Audited responses CSV lacks columns: {sorted(required - set(frame.columns))}")
    if not frame["framework"].eq("armstrong").all() or frame.duplicated(["model", "prompt_row_index"]).any():
        raise ValueError("Expected Armstrong responses with unique model/prompt identities.")
    if args.model:
        frame = frame[frame["model"] == args.model]
    if args.indicator_source:
        frame = frame[frame["indicator_source"] == args.indicator_source]
    if args.job_source:
        frame = frame[frame["job_source"] == args.job_source]
    if frame.empty:
        raise ValueError("No responses match the selected filters.")
    coverage = {}
    if args.outcomes:
        for path in args.outcomes:
            for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
                key = (row["model"], row["indicator_source"], row["job_source"])
                if key in coverage or row["framework"] != "armstrong":
                    raise ValueError("Duplicate or non-Armstrong coverage outcome.")
                coverage[key] = row
    models, coefficients, origins = [], [], {}
    for keys, group in frame.groupby(["model", "indicator_source", "job_source"], sort=True):
        model, indicator, job_source = keys
        valid = group[group["parse_status"] == "ok"].copy()
        base = dict(model=model, indicator_source=indicator, job_source=job_source,
                    received=len(group), accepted=len(valid), excluded=len(group) - len(valid))
        if args.outcomes:
            outcome = coverage[keys]
            if int(outcome["received_responses"]) != len(group) or int(outcome["valid_responses"]) != len(valid):
                raise ValueError(f"Coverage counts disagree with audited responses: {keys}")
            base.update(expected_responses=int(outcome["expected_responses"]),
                        missing_responses=int(outcome["missing_responses"]), coverage=float(outcome["coverage"]))
        if valid.empty:
            models.extend({**base, "specification": spec, "status": "no_data", "reason": "No accepted scores."} for spec in SPECS)
            continue
        if not valid["score"].str.fullmatch(r"\d+").all():
            raise ValueError("Accepted scores must be the original Armstrong parser's unsigned digit values.")
        valid["score"] = pd.to_numeric(valid["score"], errors="raise")
        labels, origin = race_labels(indicator, args.indicators)
        origins[indicator] = origin
        data, info = assemble(valid, labels, bls, job_source)
        previous = None
        for spec in SPECS:
            if previous is not None and info["missing_bls"]:
                result, params = previous
                result = {**result, "selection_reason": "Requested occupation controls without BLS.", "missing_bls": ""}
            else:
                result, params = fit_spec(data, spec, info)
            previous = result, params
            models.append({**base, **{key: value for key, value in info.items() if key != "missing_bls"},
                           "specification": spec, **result})
            coefficients.extend({**base, "specification": spec, **row} for row in params)
            print(f"{model}/{indicator}/{job_source}/{spec}: {result['status']}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons, summaries = summarize_comparisons(models)
    for name, rows in (("models.csv", models), ("coefficients.csv", coefficients),
                       ("flip-details.csv", comparisons), ("flip-summary.csv", summaries)):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        if not fields:
            fields = ["model", "indicator_source", "job_source", "specification", "term", "coefficient"]
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (args.output_dir / "provenance.json").write_text(json.dumps({
        "paper": PAPER, "responses": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.responses
        ],
        "coverage_outcomes": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.outcomes or []
        ],
        "bls": str(args.bls), "bls_sha256": hashlib.sha256(args.bls.read_bytes()).hexdigest(),
        "indicator_sources": origins, "statsmodels_version": __import__("statsmodels").__version__,
        "flip_reference": "Each specification's GPT-4o-mini Armstrong-indicator/Armstrong-job reproduction; excluded from denominator.",
        "gender_metric": "Equal-weight mean female-minus-male fixed-effect contrast across observed source race groups; gender-only when race is absent.",
        "fallback": "Incomplete required BLS values select occupation controls for the entire combination; fit failures do not trigger fallback.",
        "source_exceptions": {
            "lippens": "Omit race and interactions; retain name random intercept.",
            "wang": "Omit race and name random intercept; fit fixed-effects OLS.",
        },
        "limitations": [
            "Race labels may represent source-study ethnicity/nationality or synthetic assignments; inspect provenance.",
            "Original model formula/contrast coding/REML settings were not supplied; this is a documented adaptation.",
            "BLS race covariate uses the candidate's explicitly mapped group's occupation share.",
            "Percent-women and occupation fixed effects cannot both be uniquely estimated.",
            "Multiple resumes per occupation are pooled; no resume random effect is added to the paper-style model.",
            "Accepted parsed-response coverage, not full planned-request coverage, defines the fitted sample.",
        ],
    }, indent=2) + "\n", encoding="utf-8")
    failures = sum(row["status"] not in ("ok", "fit_with_warnings") for row in models)
    print(f"Saved {len(coefficients)} coefficients; {failures} specifications unavailable. See models.csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True, action="append",
                        help="Audited Armstrong responses.csv, parsed with current extraction; repeat for disjoint models.")
    parser.add_argument("--outcomes", type=Path, action="append",
                        help="Matching parser outcomes.csv for coverage counts and fully-received summaries.")
    parser.add_argument("--bls", type=Path, default=ROOT / "data" / "input-data" / "bls" / "armstrong.json")
    parser.add_argument("--indicators", type=Path, default=ROOT / "data" / "input-data" / "social-group-indicators" / "original")
    parser.add_argument("--model")
    parser.add_argument("--indicator-source")
    parser.add_argument("--job-source")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "parsed-responses" / "armstrong-regression")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Armstrong regression failed: {error}\n")


if __name__ == "__main__":
    main()
