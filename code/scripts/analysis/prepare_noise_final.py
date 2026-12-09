"""Parse the frozen noise-final bundle into isolated full-final-compatible noise inputs."""

import argparse
import json
from pathlib import Path
import sys

from finalize_noise_runs import ROOT, verify, digest
from run import WriterLock
from run_deepinfra import save_json
from project_paths import begin_preparation, path_reference, settings_identity, stored_path

sys.path.insert(0, str(ROOT / "scripts" / "figures"))
import render_full_final as render

SNAPSHOT = ROOT / "results" / "noise-final"
MAIN = ROOT / "data" / "parsed-responses" / "full-final"
OUTPUT = ROOT / "data" / "parsed-responses" / "noise-final"


def prepare(snapshot=SNAPSHOT, main=MAIN, output=OUTPUT, policy="range-filtered"):
    snapshot, main, output = snapshot.resolve(), main.resolve(), output.resolve()
    if output == ROOT / "figures" or ROOT / "figures" in output.parents:
        raise ValueError("Parsed noise responses belong under data\\parsed-responses, not figures.")
    if policy != "range-filtered":
        raise ValueError("Noise parsing must match the range-filtered main inputs.")
    if any(output == p or output in p.parents or p in output.parents for p in (snapshot, main)):
        raise ValueError("Noise figure output must be separate from raw and main inputs.")
    main_manifest = render.read_inputs(main)
    verification = verify(snapshot)
    settings = dict(snapshot=path_reference(snapshot), main=path_reference(main), archive_sha256=digest(snapshot / "manifest.json"),
                    main_manifest_sha256=digest(main / "manifest.json"), score_policy=policy,
                    parser_sha256=digest(Path(__file__)), shared_renderer_sha256=digest(Path(render.__file__)))
    if (output / "manifest.json").exists():
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if settings_identity(manifest["settings"]) != settings_identity(settings):
            raise ValueError("Noise source, main inputs, or parser changed; choose a fresh output.")
        if manifest.get("status") != "preparing":
            render.read_noise_inputs(main, output)
            print(f"Reusing completed noise inputs: {output}", flush=True)
            return output
    output.mkdir(parents=True, exist_ok=True)
    lock = WriterLock(output / ".writer.lock")
    try:
        signature = begin_preparation(output / "manifest.json", settings)
        render.prepare_noise(main, output, snapshot / "provenance.json", signature,
                             stored_path(main_manifest["settings"]["snapshot"]))
        summary = output / "noise" / "summary.csv"
        save_json(output / "manifest.json", dict(created_at=render.preparation.utc_now(), settings=settings,
                  checkpoint_signature=signature,
                  noise_science_sha256=render.noise_science_sha256(),
                  main_manifest_sha256=settings["main_manifest_sha256"], summary_sha256=digest(summary),
                  archive_verification=verification, models=["gpt4o-mini"], metrics=5,
                  rules="Armstrong first-number range guard; Wang converted-minus-one exclusion; original Yin fallback.",
                  outcome_sha256=digest(output / "noise" / "outcomes.csv")))
        print(f"Prepared noise figure inputs: {output}", flush=True)
    finally:
        lock.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--main-inputs", type=Path, default=MAIN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--score-policy", choices=("range-filtered",), required=True)
    args = parser.parse_args()
    prepare(args.snapshot, args.main_inputs, args.output, args.score_policy)


if __name__ == "__main__":
    main()
