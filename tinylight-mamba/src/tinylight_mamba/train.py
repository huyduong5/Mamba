"""Training entry point for TinyLight-Mamba.

Usage:
  python -m tinylight_mamba.train --config configs/model/b0_yolo26.yaml
  python -m tinylight_mamba.train --config configs/model/b3_ssg.yaml --scale p3
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import argparse
import yaml

from .logging_utils import setup_logger


def _project_root() -> Path:
    """tinylight-mamba/ (package lives in src/)."""
    return Path(__file__).resolve().parents[2]


def _repo_root() -> Path:
    """mamba_final/ (parent of tinylight-mamba/)."""
    return _project_root().parent


def main():
    parser = argparse.ArgumentParser(description="Train TinyLight-Mamba")
    parser.add_argument("--config", type=str, default="configs/model/b0_yolo26.yaml")
    parser.add_argument("--dataset-config", type=str, default=None,
                        help="Optional dataset YAML (e.g. configs/dataset/bosch.yaml)")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="results/train")
    parser.add_argument("--scale", type=str, default=None,
                        choices=["p2", "p3", "p4", "p5"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--loss-config", type=str, default=None,
                        help="Path to loss YAML (enables AS-NWD / L_TinyLight hook)")
    parser.add_argument("--no-tinylight-loss", action="store_true",
                        help="Disable TinyLight loss even if model.loss=tinylight")
    parser.add_argument("--fraction", type=float, default=None,
                        help="Use a fraction of the training set (smoke only)")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--data-yaml", type=str, default=None,
                        help="Ultralytics data YAML (e.g. <bosch>/data_tune.yaml). "
                             "Overrides <data-root>/data.yaml.")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="Ultralytics train arg, e.g. --set lr0=0.001 --set cos_lr=true")
    parser.add_argument("--loss-set", dest="loss_overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="TinyLight loss field, e.g. --loss-set kappa=2.0")
    args = parser.parse_args()

    cfg = _load_full_config(args.config, args.dataset_config)
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    dataset_cfg = cfg.get("dataset", {})
    loss_cfg_block = cfg.get("loss", {})

    # CLI overrides YAML; YAML overrides defaults
    if args.seed is None:
        args.seed = cfg.get("seed", 0)
    if args.epochs is None:
        args.epochs = train_cfg.get("epochs", 100)
    if args.batch_size is None:
        args.batch_size = train_cfg.get("batch_size", 8)
    if args.image_size is None:
        args.image_size = (
            model_cfg.get("image_size")
            or dataset_cfg.get("image_size")
            or 1280
        )
    if args.scale is None:
        args.scale = model_cfg.get("scale")
    if args.data_root is None:
        args.data_root = dataset_cfg.get("data_root", "data/bosch")

    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        candidate = _project_root() / data_root
        data_root = candidate if candidate.exists() or True else data_root

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = output_dir.name
    logger = setup_logger(run_id)

    status_path = output_dir / "status.json"
    lock_path = output_dir / ".lock"
    provenance_path = output_dir / "provenance.json"

    if not args.resume and status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("status") == "SUCCESS":
            logger.error("Run already SUCCESS. Use new output-dir.")
            sys.exit(1)

    if not args.resume and lock_path.exists():
        logger.error("Lock file exists. Another process may be running.")
        sys.exit(1)

    lock_path.write_text(str(os.getpid()))
    status_path.write_text(json.dumps({"status": "RUNNING", "run_id": run_id}))
    provenance_path.write_text(json.dumps(_build_provenance(args, cfg), indent=2))

    try:
        ultra_overrides = parse_overrides(cfg.get("ultralytics") or {}, args.overrides)
        if args.data_yaml:
            data_yaml_path = str(Path(args.data_yaml).resolve())
            if not Path(data_yaml_path).is_file():
                raise FileNotFoundError(f"--data-yaml not found: {data_yaml_path}")
        else:
            data_yaml_path = _ensure_data_ready(data_root, logger, force=args.prepare_data)
        _run_training(
            args, model_cfg, data_yaml_path, output_dir, logger,
            loss_cfg_block=loss_cfg_block,
            ultra_overrides=ultra_overrides,
        )
        status_path.write_text(json.dumps({"status": "SUCCESS", "run_id": run_id}))
        logger.info("Training completed.")
    except Exception as e:
        status_path.write_text(json.dumps({
            "status": "FAILED", "run_id": run_id, "error": str(e)
        }))
        logger.error(f"Training failed: {e}")
        raise
    finally:
        if lock_path.exists():
            lock_path.unlink()


def _load_full_config(config_path, dataset_config_path=None):
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        alt = _project_root() / path
        if alt.exists():
            path = alt
    cfg = {}
    if path.exists():
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}

    base_path = _project_root() / "configs" / "base.yaml"
    if base_path.exists():
        with open(base_path) as f:
            base = yaml.safe_load(f) or {}
        cfg = _deep_merge(base, cfg)

    if dataset_config_path:
        ds_path = Path(dataset_config_path)
        if not ds_path.is_absolute() and not ds_path.exists():
            alt = _project_root() / ds_path
            if alt.exists():
                ds_path = alt
        if ds_path.exists():
            with open(ds_path) as f:
                ds = yaml.safe_load(f) or {}
            cfg["dataset"] = {**cfg.get("dataset", {}), **ds}
    return cfg


# Set by this wrapper from its own flags; an override must not replace them silently.
RESERVED_TRAIN_KEYS = {
    "data", "epochs", "imgsz", "batch", "seed", "project", "name",
    "exist_ok", "resume", "device", "trainer", "model",
}


def _parse_kv(items) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(raw)
    return out


def parse_overrides(config_block: dict, cli_items) -> dict:
    """Ultralytics train args from the config ``ultralytics:`` block, then ``--set``."""
    merged = {**(config_block or {}), **_parse_kv(cli_items)}
    clash = sorted(set(merged) & RESERVED_TRAIN_KEYS)
    if clash:
        raise ValueError(
            f"Use the dedicated flags instead of overriding {clash} "
            "(--epochs, --batch-size, --image-size, --seed, --device, --data-yaml)"
        )
    from ultralytics.cfg import get_cfg

    unknown = sorted(set(merged) - set(vars(get_cfg())))
    if unknown:
        raise ValueError(f"Unknown Ultralytics train args: {unknown}")
    return merged


def apply_loss_overrides(loss_cfg, items):
    """Return a copy of TinyLightLossConfig with ``--loss-set`` fields replaced."""
    import dataclasses

    updates = _parse_kv(items)
    known = {f.name for f in dataclasses.fields(loss_cfg)}
    unknown = sorted(set(updates) - known)
    if unknown:
        raise ValueError(f"Unknown TinyLight loss fields: {unknown}")
    return dataclasses.replace(loss_cfg, **updates)


def _deep_merge(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _build_provenance(args, cfg):
    git_hash = None
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=str(_repo_root()),
        )
        if r.returncode == 0:
            git_hash = r.stdout.strip()
    except Exception:
        pass
    return {
        "git_hash": git_hash,
        "config": cfg,
        "cli": vars(args),
    }


def _ensure_data_ready(data_root, logger, force=False):
    data_yaml = Path(data_root) / "data.yaml"
    if data_yaml.exists() and not force:
        return str(data_yaml)

    logger.info("Preparing Bosch dataset...")
    script = _project_root() / "scripts" / "prepare_bosch.py"
    if not script.exists():
        raise FileNotFoundError(f"Missing prepare script: {script}")

    ninja = _repo_root() / "bstld-DatasetNinja"
    if not ninja.exists():
        ninja = Path("bstld-DatasetNinja")

    result = subprocess.run(
        [sys.executable, str(script),
         "--input", str(ninja),
         "--output", str(data_root)],
        capture_output=True, text=True,
    )
    logger.info(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"Data prep failed: {result.stderr}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Expected {data_yaml} after prepare_bosch")
    return str(data_yaml)


def _resolve_loss_config_path(args, model_cfg, loss_cfg_block):
    if args.no_tinylight_loss:
        return None
    if args.loss_config:
        p = Path(args.loss_config)
        if not p.is_absolute() and not p.exists():
            alt = _project_root() / p
            if alt.exists():
                return str(alt)
        return str(p)
    # model.loss: tinylight | path | true
    loss_key = model_cfg.get("loss") or (loss_cfg_block or {}).get("name")
    if loss_key in (True, "tinylight", "as_nwd", "l_tinylight"):
        default = _project_root() / "configs" / "loss" / "tinylight.yaml"
        return str(default) if default.exists() else None
    if isinstance(loss_key, str) and loss_key.endswith((".yaml", ".yml")):
        p = Path(loss_key)
        if not p.is_absolute() and not p.exists():
            alt = _project_root() / p
            if alt.exists():
                return str(alt)
        return str(p)
    return None


def _find_best_checkpoint(output_dir: Path) -> Path | None:
    direct = output_dir / "weights" / "best.pt"
    if direct.is_file():
        return direct
    found = sorted(output_dir.rglob("weights/best.pt"))
    return found[-1] if found else None


def _tinylight_trainer(model_cfg: dict, loss_cfg=None, logger=None):
    """Ultralytics rebuilds the detector from YAML inside ``train()``.

    Gates, YAML-only pretrained transfer and the box-loss swap all have to be
    applied to that rebuilt model, not to the wrapper built beforehand.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer

    from .models.registry import attach_gates, pretrained_weights

    pretrained = pretrained_weights(model_cfg)

    class TinyLightTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is None and pretrained:
                from ultralytics.nn.tasks import load_checkpoint

                weights, _ = load_checkpoint(pretrained)
                if logger:
                    logger.info(f"Backbone transfer from {pretrained}")
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            holder = type("Holder", (), {})()
            holder.model = model
            attach_gates(holder, model_cfg)
            return model

        def set_class_weights(self):
            # The criterion copies model.class_weights (cls_pw) when it is built,
            # so it must be built after Ultralytics sets them, not earlier.
            super().set_class_weights()
            if loss_cfg is None:
                return
            from ultralytics.utils.torch_utils import unwrap_model

            from .losses.ultralytics_hook import install_tinylight_criterion

            n = install_tinylight_criterion(unwrap_model(self.model), loss_cfg)
            if n == 0:
                raise RuntimeError("TinyLight loss requested but no bbox_loss was replaced")
            if logger:
                logger.info(f"TinyLight box loss installed on {n} head branch(es)")

    return TinyLightTrainer


def _run_training(args, model_cfg, data_yaml_path, output_dir, logger, loss_cfg_block=None,
                  ultra_overrides=None):
    from .models.registry import load_yolo_with_gate

    effective_cfg = dict(model_cfg)
    if args.scale is not None:
        effective_cfg["scale"] = args.scale

    logger.info(
        f"Config: {effective_cfg.get('name', 'unknown')}, "
        f"scale={effective_cfg.get('scale')}, "
        f"scan={effective_cfg.get('scan_strategy', 'N/A')}"
    )

    model, _, gate_key = load_yolo_with_gate(effective_cfg, scale_override=args.scale)
    if gate_key:
        logger.info(f"Injected gate key(s): {gate_key}")

    loss_path = _resolve_loss_config_path(args, effective_cfg, loss_cfg_block)
    tl_cfg = None
    if loss_path:
        import dataclasses

        from .losses.ultralytics_hook import load_loss_config
        tl_cfg = apply_loss_overrides(load_loss_config(loss_path), args.loss_overrides)
        logger.info(f"TinyLight loss from {loss_path}: {dataclasses.asdict(tl_cfg)}")
        (output_dir / "loss_cfg.yaml").write_text(
            yaml.dump({"loss": dataclasses.asdict(tl_cfg)}, default_flow_style=False)
        )
    elif args.loss_overrides:
        raise ValueError("--loss-set needs --loss-config (or model.loss) to enable the TinyLight loss")

    epochs = args.epochs
    batch_size = args.batch_size
    image_size = args.image_size

    if args.fast_dev_run:
        logger.info("FAST DEV RUN: 1 epoch, batch=2")
        epochs = 1
        batch_size = 2

    logger.info(
        f"Training: epochs={epochs}, imgsz={image_size}, "
        f"batch={batch_size}, seed={args.seed}"
    )

    # Absolute project path so Ultralytics does not nest under runs/detect/.
    train_kwargs = dict(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        seed=args.seed,
        project=str(output_dir.parent.resolve()),
        name=output_dir.name,
        exist_ok=True,
        resume=args.resume,
    )
    if args.device:
        train_kwargs["device"] = args.device
    if args.fraction is not None:
        train_kwargs["fraction"] = args.fraction
    if args.workers is not None:
        train_kwargs["workers"] = args.workers
    if ultra_overrides:
        logger.info(f"Ultralytics overrides: {ultra_overrides}")
        train_kwargs.update(ultra_overrides)
    (output_dir / "train_overrides.json").write_text(
        json.dumps(ultra_overrides or {}, indent=2, default=str)
    )

    from .models.registry import config_expects_gate

    train_kwargs["trainer"] = _tinylight_trainer(effective_cfg, loss_cfg=tl_cfg, logger=logger)

    model.train(**train_kwargs)

    best_pt = _find_best_checkpoint(output_dir)
    if best_pt is not None:
        logger.info(f"Best checkpoint: {best_pt}")
        # Persist model config next to weights for evaluate re-inject
        (output_dir / "model_cfg.yaml").write_text(
            yaml.dump({"model": effective_cfg}, default_flow_style=False)
        )
        if config_expects_gate(effective_cfg):
            from .models.registry import checkpoint_tinylight_keys

            keys = checkpoint_tinylight_keys(best_pt)
            if not keys:
                raise RuntimeError(
                    f"Gate config {effective_cfg.get('name')} saved {best_pt} "
                    "without any 'tinylight' weights. Refusing to treat this run as done."
                )
            logger.info(f"Checkpoint gate keys: {len(keys)} (e.g. {keys[0]})")


if __name__ == "__main__":
    main()
