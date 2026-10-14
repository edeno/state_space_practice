"""Replay one frozen Q2 validation prediction and diagnose proposal stationarity.

No fitting, optimizer changes or acceptance changes. An external watchdog caps
the entire process at60seconds. Original canary/checkpoint artifacts stay intact.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from multi_map_mechanism_validation import panels, save
from multi_map_phase3_q2_probe import (
    config,
    data_hash,
    measured_fixture,
    normalizer_trace,
    sources,
)

from state_space_practice import MultiMapPlaceFieldModel
from state_space_practice import multi_map_field_uncertainty as uncertainty


@contextmanager
def stationarity_trace(result, output):
    original = uncertainty.qualified_stationarity

    def traced(optimizer, covariance):
        gradient = np.asarray(optimizer.jac)
        step = covariance @ gradient
        eigenvalues = np.linalg.eigvalsh(covariance)
        panel = result["normalizers"][-1]["panel"]
        index = sum(
            row["panel"] == panel for row in result.setdefault("stationarity", [])
        )
        accepted = original(optimizer, covariance)
        result["stationarity"].append(
            dict(
                panel=panel,
                proposal_index=index,
                iterations=int(optimizer.nit),
                evaluations=int(optimizer.nfev),
                success=bool(optimizer.success),
                message=str(optimizer.message),
                objective=float(optimizer.fun),
                max_gradient=float(np.max(np.abs(gradient))),
                covariance_condition=float(eigenvalues[-1] / eigenvalues[0]),
                max_newton_step=float(np.max(np.abs(step))),
                squared_newton_decrement=float(gradient @ step),
                accepted=bool(accepted),
                optimizer_point=np.asarray(optimizer.x),
            )
        )
        save(output, result)
        return accepted

    uncertainty.qualified_stationarity = traced
    try:
        yield
    finally:
        uncertainty.qualified_stationarity = original


def run(receipt, output):
    if output.exists():
        raise ValueError("Preserve diagnosis receipts; choose a new output")
    retained = json.loads(receipt.read_text())
    cfg = config(retained["config"])
    initial_sources = sources()
    if (
        not retained["source_unchanged_during_run"]
        or retained["source_hashes"] != initial_sources
    ):
        raise ValueError("Replay requires the original unchanged numerical source")
    checkpoint = Path(retained["checkpoint"])
    if (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        != retained["checkpoint_sha256"]
    ):
        raise ValueError("Original checkpoint checksum mismatch")
    started = time.monotonic()
    result = dict(
        status="running",
        operation="diagnostic_replay_no_refit",
        config=cfg,
        original_receipt=str(receipt),
        original_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
        checkpoint_sha256=retained["checkpoint_sha256"],
        source_hashes=initial_sources,
        diagnostic_source_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        wall_budget_seconds=60,
        acceptance_unchanged=True,
    )
    save(output, result)
    try:
        train, validation, _, precision, masks, _ = measured_fixture(cfg)
        if (
            data_hash(train) != retained["training_sha256"]
            or data_hash(validation) != retained["validation_sha256"]
        ):
            raise ValueError("Original measured training/validation checksum mismatch")
        with np.load(checkpoint, allow_pickle=False) as c:
            model = MultiMapPlaceFieldModel.from_parameters(
                c["weights"],
                c["transition"],
                c["initial"],
                train.dt,
                penalty=cfg["penalty"] * precision,
            )
            reference = uncertainty.FieldDriftReference(
                model,
                c["modes"],
                cfg["q"],
                c["field_transform"],
                c["training_clocks"],
                c["posterior_mean"],
                c["posterior_covariance"],
                float(c["objective"]),
                True,
                train,
            )
        a, b = panels(train.n_neurons)[0]
        with normalizer_trace(result, output), stationarity_trace(result, output):
            prediction = reference.predict(
                validation,
                a,
                b,
                draws=cfg["draws"],
                seed=cfg["mc_seed"],
                min_ess=cfg["min_ess"],
                target_masks=masks,
            )
        result.update(
            status="prediction_executed",
            log_likelihood=prediction.log_likelihood,
            resolved=bool(prediction.resolved),
            ess_a=prediction.ess_conditioning,
            ess_ab=prediction.ess_joint,
        )
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    result.update(
        total_seconds=time.monotonic() - started,
        source_unchanged_during_run=sources() == initial_sources,
    )
    if not result["source_unchanged_during_run"]:
        result["status"] = "invalid_mutating_source"
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.receipt, args.output)


if __name__ == "__main__":
    main()
