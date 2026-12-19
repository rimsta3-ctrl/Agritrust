"""Load config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, override: dict) -> dict:
    """Recursive dict merge: values in `override` win; nested dicts are merged key by key."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Read a config file. A file with `extends: other.yaml` starts from that file and only
    lists what changes (used by config_greenhouse2.yaml)."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("extends", None)
    if parent:
        base = load_config(path.resolve().parent / parent)
        base.pop("_root", None)
        cfg = _merge(base, cfg)
    cfg["_root"] = str(path.resolve().parent)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    """Absolute path for cfg['paths'][key] (relative paths are relative to config.yaml)."""
    p = Path(cfg["paths"][key])
    p = p if p.is_absolute() else Path(cfg["_root"]) / p
    return p


def ensure_dirs(cfg: dict) -> None:
    for key in ("processed", "features", "models", "reports"):
        resolve_path(cfg, key).mkdir(parents=True, exist_ok=True)
    (resolve_path(cfg, "reports") / "figures").mkdir(parents=True, exist_ok=True)
