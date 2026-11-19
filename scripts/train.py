#!/usr/bin/env python3
"""Held-out-safe deep-model pilot and production runner."""
from __future__ import annotations

import argparse
import json
import pprint
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.data.loader import ECGDataset, collate_ecg
from src.data.splits import SPLITS_DIR, label_columns, load_split, mask_columns, rotation_filename
from src.evaluation.metrics import compute_metrics
from src.evaluation.plots import plot_results
from src.evaluation.results import (
    LEAD_COUNTS,
    evaluate_files,
    experiment_metadata,
    save_predictions,
    sha256_file,
)
from src.models.residual_cnn import ResidualCNN
from src.models.waveform_transformer import WaveformTransformer
from src.training.config import load_merged_config, load_yaml
from src.training.losses import build_multilabel_loss
from src.training.seed import seed_everything, seed_worker
from src.training.trainer import Trainer, resolve_device, validate_augmentation_config

ROOT = Path(__file__).resolve().parents[1]
PILOT_LEARNING_RATES = {
    "residual_cnn": (1e-3, 3e-4),
    "waveform_transformer": (3e-4, 1e-4),
}


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Cannot resolve exact Git commit for provenance") from exc


def _build_model(config: dict, num_classes: int) -> torch.nn.Module:
    model_config = dict(config["model"])
    model_config["num_classes"] = num_classes
    architecture = config["architecture"]
    if architecture == "residual_cnn":
        return ResidualCNN(**model_config)
    if architecture == "waveform_transformer":
        return WaveformTransformer(**model_config)
    raise ValueError(f"Unsupported architecture: {architecture}")


def _validate_frozen_methodology(config: dict) -> None:
    training = config["training"]
    leads = tuple(training.get("validation_lead_counts") or ())
    if leads != LEAD_COUNTS:
        raise ValueError(f"validation_lead_counts must be exactly {LEAD_COUNTS}")
    if training.get("monitor") != "mean_macro_auroc_5lead":
        raise ValueError("Frozen monitor must be mean_macro_auroc_5lead")
    if training.get("monitor_mode") != "max":
        raise ValueError("Frozen monitor_mode must be max")
    if training.get("optimizer") != "adamw":
        raise ValueError("Frozen optimizer must be adamw")
    structured = config["structured_lead_dropout"]
    if tuple(structured.get("configurations") or ()) != LEAD_COUNTS:
        raise ValueError("Structured lead configurations differ from frozen methodology")
    probabilities = tuple(float(x) for x in structured.get("probabilities") or ())
    if probabilities != (0.2, 0.2, 0.2, 0.2, 0.2):
        raise ValueError("Structured lead probabilities differ from frozen methodology")


def _load_production_learning_rate(path: Path, *, architecture: str, holdout: str) -> float:
    info = json.loads(path.read_text())
    if info.get("version") != 1:
        raise RuntimeError("Unsupported production hyperparameter schema")
    if info.get("status") != "frozen":
        raise RuntimeError("Production hyperparameters are not frozen; run pilots only")
    rates = info.get("learning_rates", {})
    try:
        value = float(rates[architecture][holdout])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Missing frozen production learning rate for {architecture}/{holdout}"
        ) from exc
    if value <= 0 or not np.isfinite(value):
        raise RuntimeError("Frozen production learning rate must be finite and positive")
    return value


def _resolve_learning_rate(args, config: dict) -> float:
    architecture = config["architecture"]
    if args.mode == "pilot":
        if args.strategy != "standard":
            raise ValueError("Pilot methodology permits standard training only")
        if args.learning_rate is None:
            raise ValueError("--learning-rate is required in pilot mode")
        value = float(args.learning_rate)
        allowed = PILOT_LEARNING_RATES[architecture]
        if value not in allowed:
            raise ValueError(
                f"Pilot learning rate for {architecture} must be one of {allowed}"
            )
        return value
    if args.learning_rate is not None:
        raise ValueError("Production learning rate comes only from the frozen hparams file")
    path = Path(args.production_hparams)
    if not path.is_absolute():
        path = ROOT / path
    return _load_production_learning_rate(
        path, architecture=architecture, holdout=args.holdout
    )


def _scalar_validation(results: dict[int, dict]) -> dict[str, dict[str, float]]:
    output = {}
    for lead, metrics in results.items():
        output[str(lead)] = {
            key: float(value)
            for key, value in metrics.items()
            if key == "loss" or (
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, bool)
            )
        }
    return output


def _make_loader(rows, *, data_root: Path, batch_size: int, shuffle: bool,
                 seed: int, num_workers: int):
    dataset = ECGDataset(
        rows.to_dict("records"),
        data_root=data_root,
        label_columns=label_columns(),
        label_mask_columns=mask_columns(),
        verify_waveform_hash=True,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker if num_workers else None,
        collate_fn=collate_ecg,
    )



def _load_augmentation_training_config(path: Path, *, seed: int) -> dict:
    if type(seed) is not int or seed < 0:
        raise ValueError("--augmentation-seed must be an explicit non-negative int")
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    info = load_yaml(source)
    expected = {"version", "name", "perturbations"}
    if set(info) != expected:
        raise ValueError(f"Augmentation config keys must be exactly {sorted(expected)}")
    if info["version"] != 1:
        raise ValueError("Unsupported augmentation config version")
    if not isinstance(info["name"], str) or not info["name"].strip():
        raise ValueError("Augmentation config name must be a nonempty string")
    perturbations = validate_augmentation_config(info["perturbations"], seed)
    return {
        "version": 1,
        "name": info["name"].strip(),
        "seed": seed,
        "config_sha256": sha256_file(source),
        "perturbations": perturbations,
    }


def _prepare_config(args) -> tuple[dict, float]:
    default = Path(args.default_config)
    architecture = Path(args.architecture_config)
    if not default.is_absolute():
        default = ROOT / default
    if not architecture.is_absolute():
        architecture = ROOT / architecture
    config = load_merged_config(default, architecture)
    config["training_strategy"] = args.strategy
    config["holdout_dataset"] = args.holdout
    config["smoke"] = bool(args.smoke)
    augmentation_path = getattr(args, "augmentation_config", None)
    augmentation_seed = getattr(args, "augmentation_seed", None)
    if augmentation_path is None:
        if augmentation_seed is not None:
            raise ValueError("--augmentation-seed requires --augmentation-config")
    else:
        if args.mode != "production":
            raise ValueError("Augmentation training uses frozen production learning rates; pilot mode is not permitted")
        if augmentation_seed is None:
            raise ValueError("--augmentation-seed is required with --augmentation-config")
        config["augmentation"] = _load_augmentation_training_config(
            augmentation_path, seed=augmentation_seed
        )
    _validate_frozen_methodology(config)
    learning_rate = _resolve_learning_rate(args, config)
    config["training"]["learning_rate"] = learning_rate
    return config, learning_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default-config", default="configs/default.yaml")
    parser.add_argument("--architecture-config", required=True)
    parser.add_argument("--strategy", choices=["standard", "structured_lead_dropout"], required=True)
    parser.add_argument("--holdout", choices=["PTB-XL", "Georgia", "Chapman-Shaoxing", "Ningbo"], required=True)
    parser.add_argument("--mode", choices=["pilot", "production"], required=True)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--production-hparams", default="configs/production_hparams.json")
    parser.add_argument("--augmentation-config", type=Path,
                        help="Optional reviewed augmentation YAML; production mode only")
    parser.add_argument("--augmentation-seed", type=int,
                        help="Explicit independent CPU RNG seed for augmentation")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")

    config, learning_rate = _prepare_config(args)
    if args.device is not None:
        config["device"] = args.device

    if args.show_config:
        pprint.pp(config)
    if args.validate_only:
        print("PASS: configuration and methodology gates validated")
        return

    if args.data_root is None or args.output_dir is None:
        raise ValueError("--data-root and --output-dir are required for execution")

    seed = int(config["seed"])
    seed_everything(seed)
    device = resolve_device(config.get("device", "auto"))
    labels = label_columns()
    training = config["training"]
    batch_size = int(training["batch_size"])
    epochs = int(training["epochs"])
    patience = int(training["early_stopping_patience"])

    train_rows = load_split(args.holdout, "train", smoke=args.smoke)
    val_rows = load_split(args.holdout, "val", smoke=args.smoke)
    if (train_rows.dataset == args.holdout).any() or (val_rows.dataset == args.holdout).any():
        raise RuntimeError("Held-out dataset appeared in development rows")

    train_loader = _make_loader(
        train_rows, data_root=args.data_root, batch_size=batch_size, shuffle=True,
        seed=seed, num_workers=args.num_workers,
    )
    val_loader = _make_loader(
        val_rows, data_root=args.data_root, batch_size=batch_size, shuffle=False,
        seed=seed, num_workers=args.num_workers,
    )

    model = _build_model(config, len(labels)).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=float(training["weight_decay"]),
    )
    criterion = build_multilabel_loss(device=device)

    def metric_fn(y_true, y_prob, label_mask=None):
        return compute_metrics(
            y_true, y_prob, label_mask, label_names=labels
        )

    structured = config["structured_lead_dropout"]
    augmentation = config.get("augmentation")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        training_strategy=args.strategy,
        lead_configurations=structured["configurations"],
        lead_probabilities=structured["probabilities"],
        metric_fn=metric_fn,
        gradient_clip_norm=float(training["gradient_clip_norm"]),
        lead_sampling_seed=seed,
        augmentation_config=(None if augmentation is None else augmentation["perturbations"]),
        augmentation_seed=(None if augmentation is None else int(augmentation["seed"])),
    )

    output = args.output_dir
    if args.resume_from is None:
        output.mkdir(parents=True, exist_ok=False)
    else:
        if not output.exists():
            raise FileNotFoundError(f"Resume output directory does not exist: {output}")
        if not args.resume_from.exists():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {args.resume_from}")
        if not (output / "INCOMPLETE").exists():
            raise RuntimeError("Refusing to resume a run that is not marked INCOMPLETE")
    incomplete = output / "INCOMPLETE"
    incomplete.write_text("Deep run incomplete; do not use this directory.\n")

    resolved = dict(config)
    resolved["runtime"] = {
        "mode": args.mode,
        "device": str(device),
        "num_workers": args.num_workers,
        "git_commit": _git_commit(),
        "n_train": int(len(train_rows)),
        "n_validation": int(len(val_rows)),
        "manifest_sha256": sha256_file(
            SPLITS_DIR / rotation_filename(args.holdout, args.smoke)
        ),
        "label_map_sha256": sha256_file(ROOT / "manifests/labels/label_map.json"),
        "threshold_policy": "per-lead" if args.mode == "production" else None,
    }
    config_path = output / "config.json"
    if args.resume_from is None:
        config_path.write_text(json.dumps(resolved, indent=2, allow_nan=False) + "\n")
    else:
        if not config_path.exists():
            raise FileNotFoundError(f"Resume config missing: {config_path}")
        previous_config = json.loads(config_path.read_text())
        if previous_config != resolved:
            raise RuntimeError("Resume run config does not match the current invocation")

    checkpoint = output / "checkpoints" / "best.pt"
    latest_checkpoint = output / "checkpoints" / "latest.pt"
    checkpoint_metadata = {
        "architecture": config["architecture"],
        "training_strategy": args.strategy,
        "held_out_dataset": args.holdout,
        "mode": args.mode,
        "smoke": bool(args.smoke),
    }
    if augmentation is not None:
        checkpoint_metadata["augmentation"] = {
            "name": augmentation["name"],
            "seed": int(augmentation["seed"]),
            "config_sha256": augmentation["config_sha256"],
        }

    history = trainer.fit_lead_conditions(
        train_loader,
        val_loader,
        epochs=epochs,
        validation_lead_counts=LEAD_COUNTS,
        monitor="macro_auroc",
        aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",
        patience=patience,
        checkpoint_path=checkpoint,
        latest_checkpoint_path=latest_checkpoint,
        resume_checkpoint_path=args.resume_from,
        checkpoint_config=resolved,
        checkpoint_metadata=checkpoint_metadata,
    )
    (output / "history.json").write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n"
    )
    best = max(history, key=lambda row: row["monitor_value"])

    selected_validation = trainer.validate_lead_conditions(
        val_loader, lead_counts=LEAD_COUNTS
    )
    summary = {
        "mode": args.mode,
        "best_epoch": int(best["epoch"]),
        "best_mean_macro_auroc": float(best["monitor_value"]),
        "selected_checkpoint_validation": _scalar_validation(selected_validation),
    }
    if augmentation is not None:
        summary["augmentation"] = checkpoint_metadata["augmentation"]

    if args.mode == "pilot":
        (output / "pilot_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        incomplete.unlink()
        print(f"PASS: pilot completed without loading held-out/test rows -> {output}")
        return

    # Production only: held-out/test data are not constructed until the selected
    # development-validation checkpoint has been restored by fit_lead_conditions.
    test_rows = load_split(args.holdout, "test", smoke=args.smoke)
    if not (test_rows.dataset == args.holdout).all():
        raise RuntimeError("Production test rows must be exactly the held-out dataset")
    test_loader = _make_loader(
        test_rows, data_root=args.data_root, batch_size=batch_size, shuffle=False,
        seed=seed, num_workers=args.num_workers,
    )
    resolved["runtime"]["n_test"] = int(len(test_rows))
    config_path.write_text(json.dumps(resolved, indent=2, allow_nan=False) + "\n")

    experiment = experiment_metadata(
        architecture=config["architecture"],
        training_strategy=args.strategy,
        held_out_dataset=args.holdout,
        seed=seed,
        smoke=bool(args.smoke),
        checkpoint=checkpoint,
        config=config_path,
    )

    prediction_paths = []
    for split, loader in (("val", val_loader), ("test", test_loader)):
        for lead in LEAD_COUNTS:
            prediction = trainer.predict(loader, lead_count=lead)
            path = output / "predictions" / f"{split}_{lead}.npz"
            save_predictions(path, prediction, split=split, experiment=experiment)
            prediction_paths.append(path)

    rows = evaluate_files(
        prediction_paths, output / "evaluation", threshold_policy="per-lead"
    )
    plot_results(
        rows,
        output / "evaluation" / "auroc_vs_leads.png",
        title=(f"{config['architecture']} — {args.strategy} — {args.holdout}"
               + ("" if augmentation is None else f" — augmentation:{augmentation['name']}")),
    )
    summary["n_test"] = int(len(test_rows))
    (output / "run_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    incomplete.unlink()
    print(f"PASS: production run completed -> {output}")


if __name__ == "__main__":
    main()
