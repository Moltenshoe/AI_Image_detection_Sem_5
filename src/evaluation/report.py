"""Phase 6 — Block 4 Markdown Report Generation."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List


def generate_markdown_report(
    comparison_summary: Dict[str, Any],
    out_path: str = "outputs/comparison/report.md",
) -> str:
    """Generate a consolidated Markdown report from `compare_experiments` output."""
    lines: List[str] = [
        "# AI-Generated Image Detection — Experiment Comparison Report",
        "",
        f"- **Experiments evaluated:** {comparison_summary.get('num_experiments', 0)}",
        f"- **Validation protocols:** {', '.join(comparison_summary.get('validation_protocols', []))}",
        "",
    ]

    notes = comparison_summary.get("comparability_notes", [])
    if notes:
        lines.append("## Comparability Notes")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    experiments = comparison_summary.get("experiments", [])
    if experiments:
        lines.extend([
            "## Summary Table",
            "",
            "| Experiment ID | Pipeline | Protocol | Res | Frac | Arch (Size) | Val ROC-AUC | Val BalAcc | Test ROC-AUC | Test BalAcc | Latency (ms/img) |",
            "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ])
        for e in experiments:
            def _fmt(v: Any) -> str:
                if v is None or (isinstance(v, float) and v != v):
                    return "—"
                if isinstance(v, float):
                    return f"{v:.4f}"
                return str(v)

            arch_str = f"{e.get('model_architecture')} ({e.get('model_variant')})"
            lines.append(
                f"| `{e.get('experiment_id')}` | {e.get('pipeline')} | {e.get('validation_protocol')} "
                f"| {e.get('resolution')} | {e.get('train_fraction')} | {arch_str} "
                f"| {_fmt(e.get('val_roc_auc'))} | {_fmt(e.get('val_balanced_accuracy'))} "
                f"| {_fmt(e.get('test_roc_auc'))} | {_fmt(e.get('test_balanced_accuracy'))} "
                f"| {_fmt(e.get('inference_ms_per_img'))} |"
            )
        lines.append("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    content = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return out_path


def generate_fusion_markdown_report(
    fusion_results_path: str,
    out_path: str = "outputs/comparison/fusion_report.md",
) -> str:
    """Generate a Markdown report for unified 3-pipeline late-fusion results."""
    with open(fusion_results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    lines: List[str] = [
        "# Unified Three-Pipeline Late-Fusion Report",
        "",
        f"- **Split:** `{data.get('split')}`",
        f"- **Calibration method:** `{data.get('calibration_method')}`",
        "",
        "## System Comparison (Identical Sample Identities)",
        "",
        "| System | Accuracy | Balanced Acc | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sys_name, sys_data in data.get("systems", {}).items():
        m = sys_data.get("metrics", {})
        lines.append(
            f"| `{sys_name}` | {m.get('accuracy', 0.0):.4f} | {m.get('balanced_accuracy', 0.0):.4f} "
            f"| {m.get('precision', 0.0):.4f} | {m.get('recall', 0.0):.4f} | {m.get('f1_score', 0.0):.4f} "
            f"| {m.get('roc_auc', 0.0):.4f} | {m.get('pr_auc', 0.0):.4f} |"
        )
    lines.append("")

    comp = data.get("complementarity", {})
    if comp:
        lines.extend([
            "## Complementarity & Error Overlap Analysis",
            "",
            f"- **Samples:** {comp.get('num_samples')}",
            f"- **Correct by all three:** {comp.get('correct_by_all_three')}",
            f"- **Missed by all three:** {comp.get('missed_by_all_three')}",
            f"- **Unique FPs (Forensic / RGB / AE):** {comp.get('unique_false_positives')}",
            f"- **Unique FNs (Forensic / RGB / AE):** {comp.get('unique_false_negatives')}",
            f"- **Detected by only one pipeline:** {comp.get('correctly_detected_by_only_one')}",
            "",
        ])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path
