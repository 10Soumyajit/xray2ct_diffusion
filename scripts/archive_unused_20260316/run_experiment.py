from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


TRAIN_SCRIPT_BY_MODEL = {
    "baseline": "scripts/train_unet_baseline.py",
    "uncertainty": "scripts/train_uncertainty_baseline.py",
    "diffusion": "scripts/train_diffusion_baseline.py",
}

EVAL_SCRIPT_BY_MODEL = {
    "baseline": "scripts/evaluate_baseline.py",
    "uncertainty": "scripts/evaluate_uncertainty_baseline.py",
    "diffusion": "scripts/evaluate_diffusion_baseline.py",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"Config must be a mapping: {path}")
    return data


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dicts(out[k], v)
        else:
            out[k] = v
    return out


def _to_cli_args(arg_map: dict[str, Any]) -> list[str]:
    args: list[str] = []
    for key, value in arg_map.items():
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif value is None:
            continue
        else:
            args.extend([flag, str(value)])
    return args


def _run_command(cmd: list[str], dry_run: bool) -> None:
    print("CMD=" + " ".join(cmd))
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run config-driven Xray->CT experiment profile")
    parser.add_argument("--profile", required=True, choices=["quick", "full"], help="Experiment profile name")
    parser.add_argument("--model", required=True, choices=["baseline", "uncertainty", "diffusion"], help="Model track")
    parser.add_argument("--phase", default="train-eval", choices=["train", "eval", "train-eval"], help="Run train, eval, or both")
    parser.add_argument("--resume", action="store_true", help="Force resume flag for training")
    parser.add_argument("--cpu", action="store_true", help="Force CPU for train/eval")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    parser.add_argument("--python", default=None, help="Python executable to use (default: current interpreter)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    defaults_cfg = _load_yaml(ROOT / "configs" / "experiments" / "defaults.yaml")
    profile_cfg = _load_yaml(ROOT / "configs" / "experiments" / f"{args.profile}.yaml")
    cfg = _merge_dicts(defaults_cfg, profile_cfg)

    model_cfg = cfg.get("models", {}).get(args.model)
    if not isinstance(model_cfg, dict):
        raise SystemExit(f"Model config missing for '{args.model}' in profile '{args.profile}'")

    python_exe = args.python or sys.executable
    train_script = ROOT / TRAIN_SCRIPT_BY_MODEL[args.model]
    eval_script = ROOT / EVAL_SCRIPT_BY_MODEL[args.model]

    train_args = dict(model_cfg.get("train", {}))
    eval_args = dict(model_cfg.get("eval", {}))

    if args.resume:
        train_args["resume"] = True
    if args.cpu:
        train_args["cpu"] = True
        eval_args["cpu"] = True

    print(f"PROFILE={args.profile}")
    print(f"MODEL={args.model}")
    print(f"PHASE={args.phase}")

    if args.phase in {"train", "train-eval"}:
        train_cmd = [python_exe, str(train_script)] + _to_cli_args(train_args)
        _run_command(train_cmd, dry_run=args.dry_run)

    if args.phase in {"eval", "train-eval"}:
        eval_cmd = [python_exe, str(eval_script)] + _to_cli_args(eval_args)
        _run_command(eval_cmd, dry_run=args.dry_run)

    print("DONE")


if __name__ == "__main__":
    main()
