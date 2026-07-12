"""Orchestrate Minimap Encoding V2 project rebuild."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOGGER = logging.getLogger("pdhms.rebuild_minimap_v2")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(description="Rebuild generated project artifacts for Minimap V2.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/PaHaW"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tasks", nargs="*", type=int)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--build-pages", action="store_true")
    parser.add_argument("--stream-logs", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    """CLI entry point."""

    args = build_parser().parse_args()
    configure_logging(args.output_root, stream=args.stream_logs)
    start = time.perf_counter()
    LOGGER.info("phase=start device=%s batch_size=%s", args.device, args.batch_size)
    checkpoint_path = args.output_root / "manifests" / "minimap_v2" / "checkpoint.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if args.clean:
        cleanup_generated_artifacts(args.dry_run)
        write_checkpoint(checkpoint_path, "clean")
    if args.generate:
        run_generate(args)
        write_checkpoint(checkpoint_path, "generate")
    if args.validate:
        run_validate(args)
        write_checkpoint(checkpoint_path, "validate")
    write_final_manifest(args, start)
    if args.build_pages:
        run_build_pages(args)
        write_checkpoint(checkpoint_path, "build-pages")

    LOGGER.info("phase=done elapsed=%.2fs", time.perf_counter() - start)
    return 0


def configure_logging(output_root: Path, *, stream: bool) -> None:
    """Configure terminal and file logging."""

    log_dir = output_root / "logs" / "minimap_v2"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(log_dir / "rebuild.log", encoding="utf-8")]
    if stream:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=True,
    )


def cleanup_generated_artifacts(dry_run: bool) -> None:
    """Delete generated artifact roots listed in the deletion manifest."""

    manifest_path = PROJECT_ROOT / "migration" / "minimap_v2" / "deletion_manifest.json"
    if not manifest_path.exists():
        LOGGER.warning("deletion_manifest_missing=%s", manifest_path)
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    workspace = Path(manifest["workspace_root"]).resolve()
    protected = {workspace / item for item in manifest.get("protected_paths", [])}
    removed: list[dict[str, object]] = []
    active_log = (PROJECT_ROOT / "outputs" / "logs" / "minimap_v2" / "rebuild.log").resolve()
    for entry in manifest.get("entries", []):
        target = Path(entry["absolute_path"]).resolve()
        if not str(target).lower().startswith(str(workspace).lower()):
            raise RuntimeError(f"Refusing to delete outside workspace: {target}")
        if any(target == item or item in target.parents for item in protected):
            raise RuntimeError(f"Refusing to delete protected path: {target}")
        LOGGER.info("cleanup dry_run=%s target=%s", dry_run, target)
        if not dry_run and target.exists():
            if target == active_log or target in active_log.parents:
                removed.extend(_clean_directory_preserving_file(target, active_log))
            elif target.is_dir():
                shutil.rmtree(target)
                removed.append({"path": str(target), "kind": "directory"})
            else:
                target.unlink()
                removed.append({"path": str(target), "kind": "file"})
    cleanup_report = PROJECT_ROOT / "migration" / "minimap_v2" / "cleanup_result.json"
    cleanup_report.write_text(json.dumps({"dry_run": dry_run, "removed": removed}, indent=2), encoding="utf-8")


def _clean_directory_preserving_file(root: Path, preserved_file: Path) -> list[dict[str, object]]:
    """Clean a directory while preserving one open log file."""

    removed: list[dict[str, object]] = []
    if not root.exists():
        return removed
    for file_path in sorted(root.rglob("*"), reverse=True):
        resolved = file_path.resolve()
        if resolved == preserved_file:
            continue
        if file_path.is_file():
            file_path.unlink()
            removed.append({"path": str(file_path), "kind": "file"})
        elif file_path.is_dir():
            try:
                file_path.rmdir()
                removed.append({"path": str(file_path), "kind": "directory"})
            except OSError:
                pass
    return removed


def run_generate(args: argparse.Namespace) -> None:
    """Run the V2 generator as a subprocess."""

    command = [
        sys.executable,
        "-u",
        "scripts/generate_minimaps.py",
        "--dataset-root",
        str(args.dataset_root),
        "--output-dir",
        "dataset/minimaps_v2",
        "--output-root",
        str(args.output_root),
        "--device",
        args.device,
        "--batch-size",
        str(args.batch_size),
        "--validate-cpu-gpu-equivalence",
        "--overwrite",
        "--stream-logs",
    ]
    if args.tasks:
        command += ["--tasks", *[str(item) for item in args.tasks]]
    LOGGER.info("running=%s", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def run_validate(args: argparse.Namespace) -> None:
    """Run the V2 validator as a subprocess."""

    command = [
        sys.executable,
        "-u",
        "scripts/validate_minimaps.py",
        "--minimaps-root",
        "dataset/minimaps_v2",
        "--output-root",
        str(args.output_root),
    ]
    LOGGER.info("running=%s", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def run_build_pages(args: argparse.Namespace) -> None:
    """Run the GitHub Pages builder as a subprocess."""

    command = [
        sys.executable,
        "-u",
        "scripts/build_github_pages.py",
        "--output-root",
        str(args.output_root),
        "--site-root",
        ".",
    ]
    LOGGER.info("running=%s", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def write_checkpoint(path: Path, phase: str) -> None:
    """Write a rebuild checkpoint."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"phase": phase, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2), encoding="utf-8")
    LOGGER.info("checkpoint=%s phase=%s", path, phase)


def write_final_manifest(args: argparse.Namespace, start: float) -> None:
    """Write the final rebuild manifest."""

    manifest_dir = args.output_root / "manifests" / "minimap_v2"
    image_manifest_path = manifest_dir / "image_manifests.json"
    image_payload = {}
    if image_manifest_path.exists():
        image_payload = json.loads(image_manifest_path.read_text(encoding="utf-8"))

    def git_value(*parts: str) -> str:
        try:
            return subprocess.check_output(["git", *parts], cwd=PROJECT_ROOT, text=True).strip()
        except Exception:
            return "unavailable"

    cuda = detect_cuda()
    manifest = {
        "github_issue": "GH-16",
        "branch": git_value("branch", "--show-current"),
        "pre_migration_tag": "pre-minimap-encoding-v2",
        "initial_commit": git_value("rev-list", "-n", "1", "pre-minimap-encoding-v2"),
        "final_commit": git_value("rev-parse", "HEAD"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_seconds": time.perf_counter() - start,
        "python_version": sys.version,
        "cuda": cuda,
        "device": args.device,
        "dataset_checksum": checksum_tree(args.dataset_root, "*.svc"),
        "metadata_checksum": checksum_file(args.dataset_root / "PaHaW_files" / "corpus_PaHaW.xlsx"),
        "svc_file_count": count_files(args.dataset_root, "*.svc"),
        "encoding_version": "2.0",
        "minimaps_generated": image_payload.get("generated", 0),
        "subjects": len({str(item.get("subject_id")) for item in image_payload.get("images", [])}),
        "failed_files": image_payload.get("failed", []),
        "warnings": sum(int(item.get("warning_count", 0)) for item in image_payload.get("images", [])),
        "tasks": sorted({int(item.get("task_id")) for item in image_payload.get("images", [])}) if image_payload.get("images") else [],
        "minimaps_by_task": minimaps_by_task(image_payload),
        "observed_width_min": observed_value(image_payload, "minimum_stroke_width", minimum=True),
        "observed_width_max": observed_value(image_payload, "maximum_stroke_width", minimum=False),
        "pressure_profiles": pressure_profiles(manifest_dir / "task_scaling_profiles.json"),
        "outputs": {
            "manifests": str(manifest_dir),
            "reports": str(args.output_root / "reports" / "minimap_v2"),
            "figures": str(args.output_root / "figures" / "minimap_v2"),
            "logs": str(args.output_root / "logs" / "minimap_v2"),
        },
        "generated_files": {
            "reports": list_relative_files(args.output_root / "reports" / "minimap_v2"),
            "figures": list_relative_files(args.output_root / "figures" / "minimap_v2"),
            "metrics": list_relative_files(args.output_root / "metrics" / "minimap_v2"),
            "pages": ["index.html", *list_relative_files(PROJECT_ROOT / "web" / "assets" / "minimap_v2")],
        },
        "removed_code_manifest": str(PROJECT_ROOT / "migration" / "minimap_v2" / "removed_code_manifest.json"),
        "cleanup_result": load_json_if_exists(PROJECT_ROOT / "migration" / "minimap_v2" / "cleanup_result.json"),
        "tests": {
            "pytest": "recorded_after_final_test_run",
            "ruff": "recorded_after_final_lint_run",
        },
        "github_pages_url": "not_verified",
        "publication_status": "not_verified",
    }
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "final_rebuild_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("final_manifest=%s", manifest_dir / "final_rebuild_manifest.json")


def detect_cuda() -> dict[str, object]:
    """Return CUDA metadata when torch is available."""

    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False}
        props = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "torch_cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": int(props.total_memory),
            "peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def checksum_file(path: Path) -> str | None:
    """Return SHA-256 for a file, or None when it is unavailable."""

    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checksum_tree(root: Path, pattern: str) -> str | None:
    """Return a deterministic checksum for a tree of files."""

    if not root.exists():
        return None
    digest = hashlib.sha256()
    for path in sorted(root.rglob(pattern)):
        if path.is_file():
            digest.update(str(path.relative_to(root)).replace("\\", "/").encode("utf-8"))
            with path.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def count_files(root: Path, pattern: str) -> int:
    """Count files matching a pattern under a root."""

    if not root.exists():
        return 0
    return sum(1 for path in root.rglob(pattern) if path.is_file())


def minimaps_by_task(image_payload: dict[str, object]) -> dict[str, int]:
    """Count generated minimaps by task."""

    counts: dict[str, int] = {}
    for item in image_payload.get("images", []):
        task = f"task_{int(item.get('task_id')):02d}"
        counts[task] = counts.get(task, 0) + 1
    return dict(sorted(counts.items()))


def observed_value(image_payload: dict[str, object], key: str, *, minimum: bool) -> int | None:
    """Return min or max observed manifest value."""

    values = [int(item[key]) for item in image_payload.get("images", []) if item.get(key) is not None]
    if not values:
        return None
    return min(values) if minimum else max(values)


def pressure_profiles(path: Path) -> dict[str, dict[str, float]]:
    """Load pressure p05/p95 profiles from the scaling profile JSON."""

    payload = load_json_if_exists(path)
    result: dict[str, dict[str, float]] = {}
    for task, item in payload.items():
        if isinstance(item, dict) and "pressure" in item:
            pressure = item["pressure"]
            result[task] = {"p05": float(pressure["p05"]), "p95": float(pressure["p95"])}
    return result


def list_relative_files(root: Path) -> list[str]:
    """List files relative to the project root."""

    if not root.exists():
        return []
    return [
        str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def load_json_if_exists(path: Path) -> dict[str, object]:
    """Load JSON or return an empty dict."""

    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
