"""Atomic run records and strict resume checks."""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..evaluation import evaluate_optimizer
from ..problem import load_instance
from .protocol import SCHEMA_VERSION, SOLVERS, canonical, digest, read_json


def provenance(backend: str) -> dict:
    package = Path(__file__).resolve().parents[1]
    files = sorted([*package.rglob("*.py"), *package.rglob("*.cpp")])
    hashes = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files}
    if backend == "cpp":
        native = importlib.util.find_spec("CVRP._cvrp_cpp")
        if native is None:
            raise ValueError("C++ extension unavailable; build it or pass --backend python")
        hashes["native_extension"] = hashlib.sha256(Path(native.origin).read_bytes()).hexdigest()
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=package, stderr=subprocess.DEVNULL,
            text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--",
             "CVRP", "pyproject.toml", "setup.py"], cwd=package.parent,
            stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    versions = {}
    for name in ("CVRP", "numpy", "matplotlib", "scipy", "pybind11"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"git_revision": revision, "git_dirty": dirty,
            "source_sha256": digest(hashes), "files_sha256": hashes,
            "python": sys.version, "platform": platform.platform(), "packages": versions}


def atomic_json(path: Path, value, compressed: bool = False) -> None:
    """Only a complete record is renamed into its final location."""
    data = canonical(value) + b"\n"
    if compressed:
        data = gzip.compress(data, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def batch_lock(output: Path):
    lock = output / ".lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"Batch is locked: {lock}. If its process stopped, remove the stale lock.") from error
    try:
        with stream:
            stream.write(f"pid={os.getpid()}\n")
        yield
    finally:
        lock.unlink(missing_ok=True)


def record_name(spec: dict) -> str:
    return f'{spec["algorithm"]}--{spec["instance"]}--{spec["seed"]}.json.gz'


def validate_record(record: dict, spec: dict, fingerprint: str) -> None:
    if (record.get("schema_version") != SCHEMA_VERSION
            or record.get("fingerprint") != fingerprint or record.get("spec") != spec):
        raise ValueError("Run identity does not match the batch")
    history, permutation = record["history"], record["best_permutation"]
    if (type(record["evaluations"]) is not int
            or not 1 <= record["evaluations"] == len(history) <= spec["budget"]
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in history)
            or type(record["quality"]) not in (int, float)
            or type(record["best_cost"]) not in (int, float)
            or record["quality"] != min(history)
            or record["best_cost"] != record["quality"]):
        raise ValueError("Invalid run history, evaluation count or Q_B")
    if (len(permutation) != spec["n"] or any(type(i) is not int for i in permutation)
            or sorted(permutation) != list(range(spec["n"]))):
        raise ValueError("Invalid best permutation")
    elapsed = record["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid elapsed time")


def read_record(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_manifest(output: Path) -> dict:
    manifest = read_json(output / "manifest.json")
    if (manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("fingerprint") != digest(manifest["identity"])):
        raise ValueError("Invalid batch manifest")
    return manifest


def iter_records(output: Path, manifest: dict):
    """Validate and yield one history at a time, including on large resumes."""
    expected = {record_name(spec): spec for spec in manifest["identity"]["plan"]["runs"]}
    for path in sorted((output / "runs").glob("*.json.gz")):
        if path.name not in expected:
            raise ValueError(f"Unexpected run file: {path.name}")
        try:
            record = read_record(path)
            validate_record(record, expected[path.name], manifest["fingerprint"])
        except (ValueError, KeyError, TypeError, OSError, EOFError, zlib.error) as error:
            raise ValueError(f"Invalid completed run {path}: {error}") from error
        yield record


def load_records(output: Path, manifest: dict) -> list[dict]:
    return list(iter_records(output, manifest))


def run_batch(plan: dict, output: Path, progress=print) -> dict:
    """Resume whole completed runs; an interrupted run is repeated from its seed."""
    identity = {"plan": plan, "provenance": provenance(plan["runs"][0]["backend"])}
    fingerprint = digest(identity)
    output.mkdir(parents=True, exist_ok=True)
    with batch_lock(output):
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            manifest = load_manifest(output)
            if manifest["fingerprint"] != fingerprint:
                raise ValueError("Configuration, selection, code or environment changed; use a new output directory")
        else:
            if any(path.name != ".lock" for path in output.iterdir()):
                raise ValueError("Output directory is not empty and has no manifest; choose an empty directory")
            manifest = {"schema_version": SCHEMA_VERSION, "identity": identity,
                        "fingerprint": fingerprint,
                        "created_utc": datetime.now(timezone.utc).isoformat()}
            atomic_json(manifest_path, manifest)
        completed = {record_name(record["spec"]) for record in iter_records(output, manifest)}
        instances, executed = {}, 0
        for index, spec in enumerate(plan["runs"], 1):
            filename = record_name(spec)
            if filename in completed:
                progress(f'[{index}/{len(plan["runs"])}] skip {filename}')
                continue
            name = spec["instance"]
            if name not in instances:
                instances[name] = load_instance(name)
            instance = instances[name]
            if instance.n != spec["n"]:
                raise ValueError("Instance customer count does not match plan")
            optimizer = SOLVERS[spec["solver"]](
                instance, budget=spec["budget"], seed=spec["seed"],
                backend=spec["backend"], **spec["parameters"])
            report = evaluate_optimizer(optimizer)
            result = report.result
            record = {"schema_version": SCHEMA_VERSION, "fingerprint": fingerprint,
                      "spec": spec, "quality": report.quality, "best_cost": result.best_cost,
                      "evaluations": result.evaluations, "elapsed_seconds": result.elapsed_seconds,
                      "best_permutation": list(result.best_permutation),
                      "history": list(result.history),
                      "diagnostics": getattr(optimizer, "diagnostics", {})}
            validate_record(record, spec, fingerprint)
            atomic_json(output / "runs" / filename, record, compressed=True)
            executed += 1
            progress(f'[{index}/{len(plan["runs"])}] {spec["algorithm"]} {name} '
                     f'seed={spec["seed"]} Q_B={report.quality:g} '
                     f'evaluations={result.evaluations}/{spec["budget"]}')
        return {"executed": executed, "skipped": len(completed), "total": len(plan["runs"])}
