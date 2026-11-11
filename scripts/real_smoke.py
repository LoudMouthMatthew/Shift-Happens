#!/usr/bin/env python3
"""Real ECG A/B/C/E integration smoke test.

This is an engineering gate, not an experiment. It uses only the saved train and
validation partitions for one held-out-dataset rotation. It never loads test rows.

Examples:
  python -m scripts.real_smoke --held-out Ningbo --dry-run
  python -m scripts.real_smoke --data-root /path/to/training --held-out Ningbo --device cpu
  python -m scripts.real_smoke --data-root /path/to/training --held-out Ningbo --device cuda
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.loader import ECGDataset, collate_ecg, read_manifest
from src.data.splits import DATASETS, label_columns, load_label_map, load_split, mask_columns
from src.models.residual_cnn import ResidualCNN
from src.models.waveform_transformer import WaveformTransformer
from src.training.checkpointing import load_checkpoint, save_checkpoint
from src.training.losses import build_multilabel_loss
from src.training.config import load_yaml
from src.training.seed import seed_everything
from src.training.trainer import Trainer, resolve_device


ROOT = Path(__file__).resolve().parents[1]
SMOKE_STANDARD_CONFIGS = (12,)
SMOKE_STRUCTURED_CONFIGS = (6, 4, 3, 2)
ARCHITECTURE_CONFIGS = {
    "residual_cnn": ROOT / "configs/rescnn.yaml",
    "waveform_transformer": ROOT / "configs/transformer.yaml",
}


def _build_smoke_model(architecture: str, num_classes: int):
    if architecture not in ARCHITECTURE_CONFIGS:
        raise ValueError(f"Unknown architecture {architecture!r}")
    config = load_yaml(ARCHITECTURE_CONFIGS[architecture])
    if config.get("architecture") != architecture:
        raise ValueError(f"Architecture config mismatch for {architecture!r}")
    model_config = dict(config.get("model") or {})
    configured_k = model_config.pop("num_classes", None)
    if configured_k not in (None, num_classes):
        raise ValueError("Architecture config num_classes disagrees with label map")
    constructors = {
        "residual_cnn": ResidualCNN,
        "waveform_transformer": WaveformTransformer,
    }
    return constructors[architecture](num_classes=num_classes, **model_config)


def _smoke_lead_configurations(strategy: str) -> tuple[int, ...]:
    """Lead pool used by the engineering smoke gate.

    Structured mode intentionally excludes 12 leads so the smoke test is
    guaranteed to exercise reduced-lead masking even with a tiny batch.
    Production Trainer defaults are unchanged.
    """
    if strategy == "standard":
        return SMOKE_STANDARD_CONFIGS
    if strategy == "structured_lead_dropout":
        return SMOKE_STRUCTURED_CONFIGS
    raise ValueError(f"Unknown training strategy {strategy!r}")


def _select_rows(held_out: str, split: str, *, max_rows: int = 4,
                 ingestion_manifest: str | Path = "manifests/data/dataset_manifest.csv.gz"):
    """Choose a tiny deterministic subset from an already-saved development split.

    Preference order: one row from each development dataset, then (for training)
    one shortest-duration row if it adds short-record coverage, then earliest
    remaining record keys. No new partitioning or membership decision occurs.
    """
    frame = load_split(held_out, split)
    if split not in {"train", "val"}:
        raise ValueError("Real smoke may use only train or val")
    if frame.empty or held_out in set(frame["dataset"]):
        raise ValueError("Development smoke split unexpectedly contains held-out dataset")

    ordered = frame.sort_values(["dataset", "record_key"], kind="mergesort")
    selected = []
    selected_keys = set()
    for dataset in DATASETS:
        if dataset == held_out:
            continue
        candidates = ordered[ordered["dataset"] == dataset]
        if not candidates.empty:
            row = candidates.iloc[0].to_dict()
            selected.append(row)
            selected_keys.add(row["record_key"])
        if len(selected) >= max_rows:
            break

    # Prefer one genuinely short training record when available, without changing
    # its saved split membership.
    if split == "train" and len(selected) < max_rows:
        durations = {
            f'{row["dataset"]}/{row["record_id"]}': float(row["duration_seconds"])
            for row in read_manifest(ingestion_manifest)
            if row.get("duration_seconds")
        }
        short = [
            row.to_dict()
            for _, row in ordered.iterrows()
            if durations.get(row["record_key"], 10.0) < 10.0
            and row["record_key"] not in selected_keys
        ]
        if short:
            row = min(short, key=lambda r: (durations[r["record_key"]], r["record_key"]))
            selected.append(row)
            selected_keys.add(row["record_key"])

    for _, row in ordered.iterrows():
        if len(selected) >= max_rows:
            break
        item = row.to_dict()
        if item["record_key"] not in selected_keys:
            selected.append(item)
            selected_keys.add(item["record_key"])

    if not selected:
        raise ValueError(f"No {split} rows selected")
    if any(row["dataset"] == held_out or row["split"] != split for row in selected):
        raise ValueError("Smoke selection crossed the saved split boundary")
    return selected


def _dry_run(held_out: str, max_rows: int):
    train = _select_rows(held_out, "train", max_rows=max_rows)
    val = _select_rows(held_out, "val", max_rows=max_rows)
    return {
        "mode": "dry-run",
        "held_out_dataset": held_out,
        "train_record_keys": [r["record_key"] for r in train],
        "validation_record_keys": [r["record_key"] for r in val],
        "test_rows_loaded": 0,
        "label_columns": label_columns(),
        "label_map_version": load_label_map()["version"],
    }


def run_real_smoke(data_root: str | Path, held_out: str, *, device="cpu",
                   strategy="standard", architecture="residual_cnn", max_rows: int = 4):
    seed_everything(42, deterministic=True)
    dev = resolve_device(device)
    label_map = load_label_map()
    columns = label_columns(label_map)
    masks = mask_columns(label_map)

    train_rows = _select_rows(held_out, "train", max_rows=max_rows)
    val_rows = _select_rows(held_out, "val", max_rows=max_rows)

    def loader(rows):
        dataset = ECGDataset(
            rows,
            data_root=data_root,
            label_columns=columns,
            label_mask_columns=masks,
            verify_waveform_hash=True,
        )
        return DataLoader(dataset, batch_size=len(rows), shuffle=False, num_workers=0,
                          collate_fn=collate_ecg)

    train_loader = loader(train_rows)
    val_loader = loader(val_rows)

    # Critical GPU invariant: place the model before constructing the optimizer.
    model = _build_smoke_model(architecture, label_map["K"]).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    smoke_lead_configs = _smoke_lead_configurations(strategy)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=build_multilabel_loss(),
        device=dev,
        training_strategy=strategy,
        lead_configurations=smoke_lead_configs,
        lead_sampling_seed=42,
    )

    train_result = trainer.train_epoch(train_loader)
    validations = trainer.validate_lead_conditions(val_loader)

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "real-smoke.pt"
        save_checkpoint(
            checkpoint,
            model=trainer.model,
            optimizer=trainer.optimizer,
            epoch=1,
            best_metric=None,
            metadata={
                "purpose": "engineering real-data smoke only",
                "held_out_dataset": held_out,
                "architecture": architecture,
                "strategy": strategy,
                "test_rows_loaded": 0,
            },
            trainer_state=trainer.state_dict(),
        )
        restored = _build_smoke_model(architecture, label_map["K"]).to(dev)
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
        payload = load_checkpoint(
            checkpoint,
            model=restored,
            optimizer=restored_optimizer,
            map_location=dev,
        )
        if payload["metadata"]["test_rows_loaded"] != 0:
            raise AssertionError("Checkpoint claims held-out/test rows were loaded")

    prediction = trainer.predict(val_loader, lead_count=12)
    expected_keys = [row["record_key"] for row in val_rows]
    if prediction["record_key"] != expected_keys:
        raise AssertionError("Prediction identities do not match selected validation rows")

    return {
        "mode": "real",
        "device": str(dev),
        "architecture": architecture,
        "strategy": strategy,
        "held_out_dataset": held_out,
        "train_record_keys": [row["record_key"] for row in train_rows],
        "validation_record_keys": expected_keys,
        "test_rows_loaded": 0,
        "label_columns": columns,
        "smoke_training_lead_pool": list(smoke_lead_configs),
        "train_loss": train_result["loss"],
        "validation_loss_by_lead": {
            str(lead): result["loss"] for lead, result in validations.items()
        },
        "checkpoint_reload": "passed",
        "prediction_identity_check": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--held-out", choices=DATASETS, default="Ningbo")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strategy", choices=["standard", "structured_lead_dropout"],
                        default="standard")
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURE_CONFIGS),
                        default="residual_cnn")
    parser.add_argument("--max-rows", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_rows < 1:
        parser.error("--max-rows must be positive")
    if not args.dry_run and args.data_root is None:
        parser.error("--data-root is required unless --dry-run is used")
    result = (_dry_run(args.held_out, args.max_rows) if args.dry_run
              else run_real_smoke(args.data_root, args.held_out, device=args.device,
                                  strategy=args.strategy, architecture=args.architecture,
                                  max_rows=args.max_rows))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
