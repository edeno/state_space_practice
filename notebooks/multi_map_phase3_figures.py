"""Render standalone figures from bound Phase 3 summaries without selecting models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def calls(summary, out):
    rows = summary["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(5, 0.22 * len(rows))), sharey=True)
    y = np.arange(len(rows))
    for ax, value, bounds, title, color in zip(
        axes,
        ("positive_procedure_flags", "abstentions"),
        ("positive_rate_interval", "abstention_rate_interval"),
        ("Positive procedure flags", "Abstentions"),
        ("#1976a3", "#b76b24"),
        strict=True,
    ):
        mean = np.array([r[value] / r["records"] for r in rows])
        ci = np.array([r[bounds] for r in rows])
        ax.errorbar(
            mean,
            y,
            xerr=np.array([mean - ci[:, 0], ci[:, 1] - mean]),
            fmt="o",
            ms=3,
            color=color,
        )
        ax.set(
            xlim=(-0.03, 1.03), xlabel="Fraction of declared recordings", title=title
        )
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(y, [f"{r['case']} (n={r['records']})" for r in rows], fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Exact recording-level binomial intervals; null positives are false calls"
    )
    fig.tight_layout()
    fig.savefig(out / "procedure-calls.svg", bbox_inches="tight")
    plt.close(fig)


def uncertainty(calibration, out):
    groups = calibration["summary"]
    rows = [
        dict(family=family, **r)
        for family in ("gamma", "gaussian")
        for r in groups[family]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, 0.23 * len(rows))), sharey=True)
    for ax, metric, title in zip(
        axes,
        ("field_coverage", "count_coverage"),
        ("Latent field intervals", "Predictive count intervals"),
        strict=True,
    ):
        for i, row in enumerate(rows):
            value = row[metric]
            if value["mean"] is None:
                continue
            error = (
                None
                if value["interval"] is None
                else np.array(
                    [
                        [value["mean"] - value["interval"][0]],
                        [value["interval"][1] - value["mean"]],
                    ]
                )
            )
            ax.errorbar(value["mean"], i, xerr=error, fmt="o", ms=3)
        ax.axvline(0.95, color="black", lw=1, ls="--")
        ax.set(
            xlim=(-0.03, 1.03),
            title=title,
            xlabel="Coverage; recording-level bootstrap intervals",
        )
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(
        range(len(rows)),
        [
            f"{r['family']}: {r['mechanism']}, {r.get('support', r.get('support_stratum'))}"
            + (f", Q={r['q']}" if "q" in r else "")
            for r in rows
        ],
        fontsize=7,
    )
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "forecast-coverage.svg", bbox_inches="tight")
    plt.close(fig)
    rows = groups["resolution"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for grid in sorted({r["grid_nodes"] for r in rows}):
        for width in sorted({r["width_cm"] for r in rows}):
            selected = sorted(
                [r for r in rows if r["grid_nodes"] == grid and r["width_cm"] == width],
                key=lambda r: r["spatial_rank"],
            )
            for ax, metric in zip(
                axes,
                ("oracle_log_field_representation_rmse", "fit_seconds"),
                strict=True,
            ):
                valid = [r for r in selected if r[metric]["mean"] is not None]
                ax.plot(
                    [r["spatial_rank"] for r in valid],
                    [r[metric]["mean"] for r in valid],
                    "o-",
                    ms=3,
                    label=f"G={grid}, width={width:g} cm",
                )
    axes[0].set(
        xlabel="Spatial rank", ylabel="Oracle physical log-field representation RMSE"
    )
    axes[1].set(xlabel="Spatial rank", ylabel="Measured fit seconds", yscale="log")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "resolution-and-cost.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    calls(json.loads((a.report / "summary.json").read_text()), a.out)
    uncertainty(json.loads((a.report / "calibration.json").read_text()), a.out)


if __name__ == "__main__":
    main()
