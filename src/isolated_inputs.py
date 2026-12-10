"""Development-only reader for independently sealed, split-specific NPZ shards."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath

import numpy as np


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Digest mismatch")
    return data


def validate_inventory(entries):
    owners = {}
    names = set()
    for entry in entries:
        split = entry["split"]
        if split not in {"train", "val", "calib", "test"} or split in names:
            raise ValueError("Invalid or duplicate split")
        names.add(split)
        if not entry["windows"] or len(entry["sha256"]) != 64:
            raise ValueError("Missing identities or digest")
        for window in entry["windows"]:
            scenario = window["scenario"]
            block = window["block"]
            if not block.startswith(f"{scenario}:") or not block.split(":")[1].isdigit():
                raise ValueError("Invalid block identifier")
            if len(window["inputs"]) != 5 or len(window["images"]) != 10:
                raise ValueError("Missing history")
            identities = [("block", block)]
            for row in [*window["inputs"], window["target"]]:
                identities.append(("row", scenario, int(row)))
            for image in window["images"]:
                path = PurePosixPath(image.replace("\\", "/").casefold())
                if path.is_absolute() or ".." in path.parts or not path.parts or ":" in str(path):
                    raise ValueError("Require normalized relative image paths")
                identities.append(("image", str(path)))
            for key in identities:
                if owners.setdefault(key, split) != split:
                    raise ValueError("Cross-split identity collision")
    if names != {"train", "val", "calib", "test"}:
        raise ValueError("Incomplete split inventory")


def load_shard(directory, manifest_sha256, split, purpose):
    if (split, purpose) not in {("train", "optimization"), ("val", "selection")}:
        raise PermissionError("Reserved or incompatible purpose")
    directory = Path(directory).resolve()
    entries = json.loads(checked_bytes(directory / "inventory.json", manifest_sha256))
    validate_inventory(entries)
    entry = next(e for e in entries if e["split"] == split)
    path = directory / f"{split}.npz"
    if path.is_symlink() or path.resolve() != path:
        raise PermissionError("Indirect shard path")
    with np.load(io.BytesIO(checked_bytes(path, entry["sha256"])), allow_pickle=False) as data:
        expected = [w["id"] for w in entry["windows"]]
        if len(set(expected)) != len(expected) or data["ids"].tolist() != expected:
            raise ValueError("Shard identity mismatch")
        arrays = {key: data[key] for key in ("gps", "profiles", "features")}
        if any(len(a) != len(expected) or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Corrupt shard")
        return arrays
