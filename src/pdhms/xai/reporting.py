"""Reports and static HTML pages for Minimap V2 XAI analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pdhms.utils.io import ensure_directory


def write_markdown(path: Path, content: str) -> None:
    """Write a Markdown report."""

    ensure_directory(path.parent)
    path.write_text(content, encoding="utf-8")


def metrics_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    """Render a compact Markdown table."""

    if not rows:
        return "_No rows generated._"
    frame = pd.DataFrame(rows)
    available = [column for column in columns if column in frame.columns]
    if not available:
        return "_No requested columns generated._"
    table_rows = []
    table_rows.append("| " + " | ".join(available) + " |")
    table_rows.append("| " + " | ".join("---" for _ in available) + " |")
    for _, row in frame[available].iterrows():
        values = []
        for column in available:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        table_rows.append("| " + " | ".join(values) + " |")
    return "\n".join(table_rows)


def write_methodology_report(path: Path, *, source_experiment: dict[str, object]) -> None:
    """Write the XAI methodology report."""

    write_markdown(
        path,
        "\n".join(
            [
                "# XAI Methodology",
                "",
                "This analysis explains the already trained direct ResNet-18 Minimap V2 classifier.",
                "No scientific classification model was retrained, and no augmentation was applied during explanations.",
                "Explanations are generated only for outer-test images using checkpoints that did not train on the explained subject.",
                "",
                "## Explained Experiment",
                f"- Source experiment: {source_experiment['namespace']}",
                f"- Augmentation: {source_experiment['augmentation']}",
                f"- Macro F1: {source_experiment['macro_f1']:.10f}",
                f"- Balanced accuracy: {source_experiment['balanced_accuracy']:.10f}",
                f"- ROC AUC: {source_experiment['roc_auc']:.10f}",
            ]
        ),
    )


def write_analysis_report(
    path: Path,
    *,
    title: str,
    body: str,
    rows: list[dict[str, object]] | None = None,
    columns: list[str] | None = None,
) -> None:
    """Write a general analysis report."""

    parts = [f"# {title}", "", body]
    if rows is not None and columns is not None:
        parts.extend(["", metrics_table(rows, columns)])
    write_markdown(path, "\n".join(parts))


def write_ieee_report(
    path: Path,
    *,
    source_experiment: dict[str, object],
    xai_summary: dict[str, object],
    channel_rows: list[dict[str, object]],
    method_rows: list[dict[str, object]],
    sanity_rows: list[dict[str, object]],
) -> None:
    """Write the scientific XAI report in the requested structure."""

    channel_table = metrics_table(
        channel_rows,
        ["group", "pressure_R_mean", "altitude_G_mean", "azimuth_B_mean", "n"],
    )
    method_table = metrics_table(
        method_rows,
        ["method", "deletion_auc", "insertion_auc", "stability", "foreground_ratio", "runtime_seconds"],
    )
    sanity_table = metrics_table(
        sanity_rows,
        ["sanity_check", "gradcam_similarity", "ig_similarity", "status"],
    )
    sections = [
        "# IEEE ResNet-18 Minimap V2 XAI Report",
        "",
        "## Motivation",
        "The direct ResNet-18 classifier operates on RGB Minimap Encoding V2 images. This report adds model-level attribution analysis without changing the classifier.",
        "",
        "## Research Questions",
        "- RQ1: Which spatial regions of Minimap V2 influence ResNet-18 predictions?",
        "- RQ2: What are the relative contributions of pressure, altitude, and azimuth channels?",
        "- RQ3: Are the explanations faithful to the model predictions?",
        "- RQ4: Are the explanations stable across repeated subject-grouped models?",
        "- RQ5: How do explanations differ between correct and incorrect predictions?",
        "",
        "## Minimap Encoding V2",
        "Only PNG Minimap V2 images, subject IDs, task IDs, labels, predictions, checkpoints, manifests, and splits were used.",
        "",
        "## Explained ResNet-18 Model",
        f"The selected experiment was `{source_experiment['namespace']}` because it had the highest completed ResNet-18 weighted-ensemble Macro F1.",
        f"Macro F1 was {source_experiment['macro_f1']:.4f}, balanced accuracy was {source_experiment['balanced_accuracy']:.4f}, and ROC AUC was {source_experiment['roc_auc']:.4f}.",
        "",
        "## OOF Explanation Protocol",
        "Each explanation used the checkpoint for the same repeat, outer fold, and task in which the subject was in the outer test set. Leakage checks rejected any subject present in checkpoint training_subject_ids.",
        "",
        "## Grad-CAM",
        "Grad-CAM used `model.layer4[-1]` and the predicted class as the primary target. True-class and alternative-class maps were also saved for error analysis.",
        "",
        "## Integrated Gradients",
        "Integrated Gradients used a white-canvas baseline after the same ImageNet normalization as the ResNet-18 input. Channel attributions map to pressure R, altitude G, and azimuth B.",
        "",
        "## Occlusion Sensitivity",
        "Occlusion sensitivity used white normalized replacement windows and measured the probability drop for the predicted class.",
        "",
        "## Spatial Attribution",
        f"Generated outer-test explanations: {xai_summary['outer_test_explanations']}. Leakage violations: {xai_summary['leakage_violations']}.",
        "",
        "## Semantic Channel Attribution",
        channel_table,
        "",
        "## Faithfulness Evaluation",
        method_table,
        "",
        "## Stability Evaluation",
        "Stability was estimated by comparing repeated OOF maps for the same subject, task, and method.",
        "",
        "## Sanity Checks",
        sanity_table,
        "",
        "## Correct and Incorrect Predictions",
        "Group-level maps were generated for true positives, true negatives, false positives, and false negatives. These are descriptive model-attribution summaries, not causal findings.",
        "",
        "## Task-Level Analysis",
        "Task-level heatmaps were generated for tasks 1, 3, and 7 using the common Minimap canvas while noting individual handwriting alignment differences.",
        "",
        "## Discussion",
        "The maps identify regions and semantic channels associated with model output. They do not establish clinical or neurological causality.",
        "",
        "## Threats to Validity",
        "The dataset is small, spatial alignment is imperfect, and ImageNet pretraining may not be optimal for minimap signatures.",
        "",
        "## Reproducibility",
        "The manifest records the issue, branch, commit, checkpoints, checksums, preprocessing, XAI parameters, CUDA state, outputs, and test status.",
        "",
        "## Conclusions",
        "XAI analysis provides a reproducible audit layer over the fixed ResNet-18 predictions, with explicit leakage checks and quantitative fidelity/stability summaries.",
    ]
    write_markdown(path, "\n".join(sections))


def write_html_index(
    *,
    index_rows: list[dict[str, object]],
    channel_rows: list[dict[str, object]],
    faithfulness_rows: list[dict[str, object]],
    stability_rows: list[dict[str, object]],
    pages_dir: Path,
) -> None:
    """Write a static interactive XAI index and per-subject/task pages."""

    ensure_directory(pages_dir)
    subject_pages = pages_dir / "subjects"
    ensure_directory(subject_pages)
    channel_by_key = {(str(r["subject_id"]), int(r["task_id"]), int(r["repeat"])): r for r in channel_rows}
    faith_by_key = {
        (str(r["subject_id"]), int(r["task_id"]), int(r["repeat"]), str(r["method"])): r for r in faithfulness_rows
    }
    stability_by_key = {(str(r["subject_id"]), int(r["task_id"]), str(r["method"])): r for r in stability_rows}
    cards = []
    for row in index_rows:
        subject_page_name = f"subject_{row['subject_id']}_task_{row['task_id']}.html"
        cards.append(
            f"<article class='card' data-subject='{row['subject_id']}' data-task='{row['task_id']}' "
            f"data-label='{row['true_label']}' data-prediction='{row['predicted_label']}' "
            f"data-correct='{row['correctness']}' data-repeat='{row['repeat']}'>"
            f"<h2>S{row['subject_id']} T{row['task_id']} R{row['repeat']}</h2>"
            f"<p>{row['true_label']} -> {row['predicted_label']} p={float(row['predicted_probability']):.3f}</p>"
            f"<a href='subjects/{subject_page_name}'>details</a>"
            f"<img src='../../xai/minimap_v2_resnet18/gradcam/{row['base_name']}_overlay_224.png' alt='Grad-CAM overlay'>"
            "</article>"
        )
        subject_rows = [r for r in index_rows if str(r["subject_id"]) == str(row["subject_id"]) and int(r["task_id"]) == int(row["task_id"])]
        detail_cards = []
        for detail in subject_rows:
            detail_key = (str(detail["subject_id"]), int(detail["task_id"]), int(detail["repeat"]))
            channel = channel_by_key.get(detail_key, {})
            grad_faith = faith_by_key.get((*detail_key, "gradcam"), {})
            stability = stability_by_key.get((str(detail["subject_id"]), int(detail["task_id"]), "gradcam"), {})
            detail_cards.append(
                "<section>"
                f"<h2>Repeat {detail['repeat']} fold {detail['outer_fold']}</h2>"
                f"<p>Checkpoint: {detail['checkpoint']}</p>"
                f"<p>Probability PD: {float(detail['predicted_probability']):.4f}</p>"
                f"<p>RGB importance R/G/B: {float(channel.get('pressure_R', 0.0)):.3f} / "
                f"{float(channel.get('altitude_G', 0.0)):.3f} / {float(channel.get('azimuth_B', 0.0)):.3f}</p>"
                f"<p>Grad-CAM deletion/insertion AUC: {float(grad_faith.get('deletion_auc', 0.0)):.3f} / "
                f"{float(grad_faith.get('insertion_auc', 0.0)):.3f}</p>"
                f"<p>Grad-CAM stability cosine: {float(stability.get('cosine_similarity', 0.0)):.3f}</p>"
                "<div class='grid'>"
                f"<img src='../../../{detail['image_path']}' alt='Original minimap'>"
                f"<img src='../../../outputs/xai/minimap_v2_resnet18/gradcam/{detail['base_name']}_overlay_512.png' alt='Grad-CAM'>"
                f"<img src='../../../outputs/xai/minimap_v2_resnet18/integrated_gradients/{detail['base_name']}_overlay_512.png' alt='Integrated Gradients'>"
                f"<img src='../../../outputs/xai/minimap_v2_resnet18/occlusion/{detail['base_name']}_overlay_512.png' alt='Occlusion'>"
                "</div></section>"
            )
        (subject_pages / subject_page_name).write_text(
            html_shell(f"S{row['subject_id']} task {row['task_id']}", "\n".join(detail_cards)),
            encoding="utf-8",
        )
    controls = """
<div class='controls'>
  <input id='subject' placeholder='subject'>
  <select id='task'><option value=''>task</option><option>1</option><option>3</option><option>7</option></select>
  <select id='label'><option value=''>label</option><option>H</option><option>PD</option></select>
  <select id='prediction'><option value=''>prediction</option><option>H</option><option>PD</option></select>
  <select id='correct'><option value=''>correctness</option><option>true</option><option>false</option></select>
</div>
"""
    script = """
<script>
function applyFilters() {
  const subject = document.querySelector('#subject').value;
  const task = document.querySelector('#task').value;
  const label = document.querySelector('#label').value;
  const prediction = document.querySelector('#prediction').value;
  const correct = document.querySelector('#correct').value;
  document.querySelectorAll('.card').forEach(card => {
    const keep = (!subject || card.dataset.subject.includes(subject)) &&
      (!task || card.dataset.task === task) &&
      (!label || card.dataset.label === label) &&
      (!prediction || card.dataset.prediction === prediction) &&
      (!correct || card.dataset.correct === correct);
    card.style.display = keep ? '' : 'none';
  });
}
document.querySelectorAll('input,select').forEach(el => el.addEventListener('input', applyFilters));
</script>
"""
    body = controls + "<main class='cards'>" + "\n".join(cards) + "</main>" + script
    (pages_dir / "index.html").write_text(html_shell("Minimap V2 ResNet-18 XAI", body), encoding="utf-8")


def html_shell(title: str, body: str) -> str:
    """Return a minimal static HTML document."""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 0; color: #1f2933; background: #f7f8fa; }}
header, .controls {{ padding: 16px 24px; background: white; border-bottom: 1px solid #d9dee7; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 8px; position: sticky; top: 0; z-index: 2; }}
input, select {{ padding: 8px; border: 1px solid #b8c0cc; border-radius: 4px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; padding: 16px; }}
.card, section {{ background: white; border: 1px solid #d9dee7; border-radius: 6px; padding: 12px; }}
.card img {{ width: 100%; height: auto; display: block; margin-top: 8px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
.grid img {{ width: 100%; background: white; border: 1px solid #d9dee7; }}
h1, h2 {{ margin: 0 0 8px; }}
a {{ color: #2457a6; }}
</style>
</head>
<body>
<header><h1>{title}</h1></header>
{body}
</body>
</html>
"""
