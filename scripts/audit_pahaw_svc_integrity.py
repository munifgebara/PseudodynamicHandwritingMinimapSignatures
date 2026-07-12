"""Audit PaHaW `.svc` files for declared-count and row-format integrity."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pdhms.pahaw.svc_integrity import audit_svc_tree, summarize_svc_integrity
from pdhms.utils.experiment_io import save_csv, save_json, save_markdown
from pdhms.utils.io import ensure_directory


def build_parser() -> argparse.ArgumentParser:
    """Build the SVC audit parser."""

    parser = argparse.ArgumentParser(description="Audit PaHaW SVC file integrity.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/PaHaW"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser


def main() -> int:
    """CLI entry point."""

    args = build_parser().parse_args()
    metrics_dir = args.output_root / "metrics" / "lbp_svm_v2_corrected"
    reports_dir = args.output_root / "reports" / "lbp_svm_v2_corrected"
    ensure_directory(metrics_dir)
    ensure_directory(reports_dir)

    records = audit_svc_tree(args.dataset_root)
    summary = summarize_svc_integrity(records)
    save_csv([record.to_dict() for record in records], metrics_dir / "svc_integrity_audit.csv")
    save_json(
        {"summary": summary, "records": [record.to_dict() for record in records]},
        metrics_dir / "svc_integrity_audit.json",
    )
    save_markdown(_report(summary), reports_dir / "svc_integrity_audit.md")

    print("PaHaW SVC integrity audit:")
    print(f"  Total files: {summary.get('total_files')}")
    print(f"  Valid files: {summary.get('valid_files')}")
    print(f"  Inconsistent files: {summary.get('inconsistent_files')}")
    print(f"  Outputs: {metrics_dir}")
    return 0


def _report(summary: dict[str, object]) -> str:
    affected = summary.get("affected_files", [])
    affected_rows = []
    if isinstance(affected, list):
        for row in affected:
            if isinstance(row, dict):
                affected_rows.append(
                    "| "
                    + " | ".join(
                        str(row.get(key, ""))
                        for key in ("subject_id", "task_id", "status", "mismatch_absolute", "path")
                    )
                    + " |"
                )
    table = "\n".join(
        [
            "| subject_id | task_id | status | mismatch_absolute | path |",
            "|---|---:|---|---:|---|",
            *affected_rows,
        ]
    )
    return f"""# SVC Integrity Audit

- Total files: {summary.get('total_files')}
- Valid files: {summary.get('valid_files')}
- Inconsistent files: {summary.get('inconsistent_files')}
- Files with mismatched declared counts: {summary.get('declared_count_mismatch_files')}
- Files with malformed rows: {summary.get('malformed_row_files')}
- Empty files: {summary.get('empty_files')}
- Unreadable files: {summary.get('unreadable_files')}
- Max mismatch absolute: {summary.get('max_mismatch_absolute')}
- Max mismatch percentage: {summary.get('max_mismatch_percentage')}

## Affected Files

{table if affected_rows else 'N/A'}
"""


if __name__ == "__main__":
    raise SystemExit(main())
