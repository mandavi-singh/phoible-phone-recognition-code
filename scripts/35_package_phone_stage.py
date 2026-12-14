"""Verify the phone-stage package and build the transfer archives.

The runner must download nothing, so this script is the only place that turns the
working tree into a shippable package. It

  1. verifies every manifest row against its WAV (existence, full sha256, clip_id),
  2. compares the verified clip count with the frozen selection summary,
  3. writes a core archive (manifests, configs, docs, scripts, tables) and one
     audio archive per language (stored, not deflated: WAVs do not compress),
  4. writes PACKAGE.json with every archive sha256 and the audit totals.

Nothing is deleted or rewritten. A failed check stops the script.
"""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CORE_FILES = [
    "configs/phone_stage_policy.json",
    "configs/phone_stage_scoring.json",
    "configs/phone_stage_analysis.json",
    "configs/phone_stage_output_row.schema.json",
    "LICENSES.md",
    "results/phone_stage/languages.csv",
    "results/phone_stage/languages_meta.json",
    "results/phone_stage/selection_summary.csv",
    "results/phone_stage/timing_benchmark.json",
    "docs/phone_stage_interface.md",
    "docs/phone_stage_third_recognizer.md",
    "scripts/31_select_phone_sentences.py",
    "scripts/32_fetch_phone_audio.py",
    "scripts/33_phone_runner_demo.py",
    "scripts/34_summarize_phone.py",
    "scripts/36_run_phone_zipa.py",
    "scripts/37_run_phone_allosaurus.py",
    "scripts/38_run_phone_wav2vec2.py",
    "work/audit_phone_runs.py",
    "work/verify_decode_determinism.py",
    "work/rescore_phone_rows.py",
    "work/audit_symbol_coverage.py",
    "work/sensitivity_cls_gaps.py",
    "work/exploratory_posthoc.py",
    "work/reference_sensitivity_espeak.py",
    "work/robustness_extras.py",
    "work/report_exclusions.py",
    "work/analyze_wav2vec2.py",
    "work/check_wav2vec2_determinism.py",
    "work/check_wav2vec2_hygiene.py",
    "work/emit_ceiling.py",
    "work/model_rank_table.py",
    "work/floor_sensitivity.py",
    "work/paper_table_registry.py",
    "work/check_paper_tables.py",
    "work/check_latex_source.py",
    "work/make_anonymous_pack.py",
    "work/make_paper_tables.py",
    "work/make_paper_pack.py",
    "work/stability_checks.py",
    "work/error_direction.py",
    "work/make_reference_sheet.py",
    "work/render_phone_status.py",
    "work/insert_phone_results.py",
    "tests/test_phone_stage_scoring.py",
    "tests/test_phone_summarize.py",
    "src/inventory_speech/phone_stage.py",
    "src/inventory_speech/categorical.py",
    "src/inventory_speech/__init__.py",
]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def zip_sha256(path):
    return file_sha256(path)


def verify_manifests(expectations, allow_partial):
    reports = {}
    for manifest_path in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
        if manifest_path.name.endswith(".validation_sample.csv"):
            continue
        config = manifest_path.stem
        frame = pd.read_csv(manifest_path)
        problems = []
        if frame.sentence_id.duplicated().any():
            problems.append("duplicate sentence_id")
        if frame.clip_id.duplicated().any():
            problems.append("duplicate clip_id")
        verified = 0
        bytes_total = 0
        for row in frame.itertuples():
            wav = ROOT / row.wav_path
            if not wav.exists():
                problems.append(f"{row.clip_id}: missing {row.wav_path}")
                continue
            digest = file_sha256(wav)
            if digest != row.sha256 or digest[:16] != row.clip_id:
                problems.append(f"{row.clip_id}: sha256 mismatch")
                continue
            verified += 1
            bytes_total += wav.stat().st_size
        expected = expectations.get(config)
        if expected is not None and expected != len(frame):
            problems.append(f"manifest {len(frame)} clips != selection summary {expected}")
        if problems:
            message = f"{config}: " + "; ".join(problems[:6])
            if allow_partial:
                print(f"WARN {message}", flush=True)
            else:
                raise SystemExit(message)
        reports[config] = {"clips": len(frame), "verified": verified,
                           "audio_bytes": bytes_total,
                           "sentences": int(frame.sentence_id.nunique()),
                           "manifest_sha256": file_sha256(manifest_path)}
    return reports


def add_core(zip_path, extra):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in CORE_FILES + extra:
            path = ROOT / relative
            if not path.exists():
                print(f"WARN core file missing: {relative}", flush=True)
                continue
            archive.write(path, relative)
        for selection in sorted((ROOT / "manifests" / "phone").glob("*.selection.json")):
            archive.write(selection, selection.relative_to(ROOT))
        for manifest in sorted((ROOT / "manifests" / "phone").glob("*.csv")):
            archive.write(manifest, manifest.relative_to(ROOT))
    return zip_path


def add_results(zip_path):
    """Archive the decoded rows, tables and audits (not the demo/smoke files)."""
    keep = []
    base = ROOT / "results" / "phone_stage"
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if path.name.startswith("demo_") or path.name.endswith(".tmp"):
            continue
        keep.append(relative)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in keep:
            archive.write(ROOT / relative, relative)
    return zip_path, len(keep)


def add_audio(zip_path, config, clip_ids):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        directory = ROOT / "work" / "phone_audio" / config
        for clip in sorted(clip_ids):
            wav = directory / f"{clip}.wav"
            if not wav.exists():
                raise SystemExit(f"{config}: missing {wav}")
            archive.write(wav, wav.relative_to(ROOT))
    return zip_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="dist/phone_stage")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--with-results", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    summary = pd.read_csv(ROOT / "results" / "phone_stage" / "selection_summary.csv")
    expectations = dict(zip(summary.config, summary.sent))

    print("verifying manifests and WAV hashes", flush=True)
    reports = verify_manifests(expectations, args.allow_partial)
    total_clips = sum(report["clips"] for report in reports.values())
    total_bytes = sum(report["audio_bytes"] for report in reports.values())
    print(f"{len(reports)} manifests, {total_clips} clips, {total_bytes / 2**30:.2f} GiB audio",
          flush=True)
    if any(report["clips"] != report["verified"] for report in reports.values()):
        raise SystemExit("some WAVs failed verification")

    if args.verify_only:
        print(json.dumps(reports, indent=1))
        return

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    core = add_core(out_dir / "phone_stage_core.zip", ["RUN_STATUS.md"])
    archives = [{"name": core.name, "sha256": zip_sha256(core),
                 "bytes": core.stat().st_size, "kind": "core"}]
    print(f"wrote {core.name} {core.stat().st_size / 2**20:.1f} MiB", flush=True)

    if not args.no_audio:
        for config, report in sorted(reports.items()):
            frame = pd.read_csv(ROOT / "manifests" / "phone" / f"{config}.csv")
            path = add_audio(out_dir / f"audio_{config}.zip", config, frame.clip_id)
            archives.append({"name": path.name, "sha256": zip_sha256(path),
                             "bytes": path.stat().st_size, "kind": "audio",
                             "fleurs_config": config, "clips": report["clips"]})
            print(f"wrote {path.name} {path.stat().st_size / 2**20:.1f} MiB", flush=True)

    if args.with_results:
        path, n_files = add_results(out_dir / "phone_stage_results.zip")
        archives.append({"name": path.name, "sha256": zip_sha256(path),
                         "bytes": path.stat().st_size, "kind": "results",
                         "files": n_files})
        print(f"wrote {path.name} {path.stat().st_size / 2**20:.2f} MiB ({n_files} files)",
              flush=True)

    package = {
        "package_id": "phone_stage_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_languages": len(reports),
        "n_clips": total_clips,
        "audio_bytes": total_bytes,
        "per_language": reports,
        "archives": archives,
        "policy_sha256": file_sha256(ROOT / "configs" / "phone_stage_policy.json"),
        "scoring_sha256": file_sha256(ROOT / "configs" / "phone_stage_scoring.json"),
        "analysis_sha256": file_sha256(ROOT / "configs" / "phone_stage_analysis.json"),
        "note": "No FLEURS Parquet, no model weights and no signed URLs are included. "
                "Every manifest row was verified against its WAV before packaging.",
    }
    (out_dir / "PACKAGE.json").write_text(json.dumps(package, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'PACKAGE.json'}", flush=True)


if __name__ == "__main__":
    main()
