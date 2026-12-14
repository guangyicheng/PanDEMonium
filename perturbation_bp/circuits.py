"""Find ``.stim`` circuits and read their metadata.

Metadata comes from the filename, in the sinter ``key=value,key=value`` style::

    circuit=bicycle_bivariate_18_4_3_memory_X,distance=3,rounds=3,error_rate=0.008,
    noise_model=uniform_circuit,basis=CX,A=x+1+y,B=x+1+xy^2.stim

Values are typed (``3`` -> int, ``0.008`` -> float, anything else stays a
string).  When the ``circuit`` value has the form ``<code>_memory_<basis>``, two
derived keys are added: ``code`` (e.g. ``bicycle_bivariate_18_4_3``) and
``memory`` (e.g. ``X``, ``Z``, ``choi_XZ``).

A circuit whose name does not follow that pattern can carry a sidecar
``<same name>.json`` holding a metadata object; its keys are merged over (and
take precedence over) anything parsed from the name.  A circuit with neither is
still usable, identified by ``{"circuit": <file stem>}``, with a warning.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import stim

_MEMORY_RE = re.compile(r"^(?P<code>.+)_memory_(?P<memory>[^_].*)$")


@dataclass(frozen=True)
class CircuitFile:
    path: Path
    metadata: dict = field(hash=False)


_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _typed(value: str):
    # Explicit patterns rather than int()/float(), which accept underscores
    # (int("12_12") == 1212) and words like "inf".
    if _INT_RE.fullmatch(value):
        return int(value)
    if _FLOAT_RE.fullmatch(value):
        return float(value)
    return value


def parse_circuit_name(stem: str) -> dict | None:
    """Parse ``key=value,...`` metadata from a filename stem, or ``None``."""
    meta = {}
    for part in stem.split(","):
        key, sep, value = part.partition("=")
        if not sep or not key or key in meta:
            return None
        meta[key] = _typed(value)
    circuit = meta.get("circuit")
    if isinstance(circuit, str):
        m = _MEMORY_RE.match(circuit)
        if m:
            meta.setdefault("code", m["code"])
            meta.setdefault("memory", m["memory"])
    return meta


def read_metadata(path: Path) -> dict:
    """Metadata for one circuit: parsed filename, overridden by a sidecar JSON."""
    meta = parse_circuit_name(path.stem)
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        with open(sidecar) as f:
            extra = json.load(f)
        if not isinstance(extra, dict):
            raise ValueError(f"{sidecar}: expected a JSON object")
        meta = {**(meta or {}), **extra}
    if meta is None:
        warnings.warn(
            f"{path.name}: name is not key=value metadata and there is no "
            f"{sidecar.name}; identifying it by its file name only",
            stacklevel=2,
        )
        meta = {"circuit": path.stem}
    return meta


def _load_manifest(path: Path) -> list[CircuitFile]:
    with open(path) as f:
        entries = json.load(f)
    out = []
    for e in entries:
        e = dict(e)
        p = Path(e.pop("path"))
        if not p.is_absolute():
            p = path.parent / p
        for k in ("num_detectors", "num_observables", "num_mechanisms"):
            e.pop(k, None)
        out.append(CircuitFile(path=p, metadata=e))
    return out


def discover(paths) -> list[CircuitFile]:
    """All circuits under ``paths``.

    Each entry may be a ``.stim`` file, a directory (searched recursively), or a
    ``.json`` manifest written by :func:`write_manifest`.  Results are sorted by
    path, and a file reached twice is listed once.
    """
    found: dict[Path, CircuitFile] = {}
    for raw in paths:
        p = Path(raw)
        if p.suffix == ".json" and p.is_file():
            items = _load_manifest(p)
        elif p.suffix == ".stim" and p.is_file():
            items = [CircuitFile(p, read_metadata(p))]
        elif p.is_dir():
            items = [CircuitFile(f, read_metadata(f)) for f in sorted(p.rglob("*.stim"))]
        else:
            raise FileNotFoundError(f"no .stim file, directory or manifest at {p}")
        for c in items:
            found.setdefault(c.path.resolve(), c)
    return sorted(found.values(), key=lambda c: str(c.path))


def _matches(value, wanted) -> bool:
    if isinstance(wanted, str):
        return isinstance(value, str) and fnmatch.fnmatchcase(value, wanted)
    if isinstance(wanted, bool) or isinstance(value, bool):
        return value is wanted
    if isinstance(wanted, (int, float)) and isinstance(value, (int, float)):
        return math.isclose(value, wanted, rel_tol=1e-9, abs_tol=0.0)
    return value == wanted


def select(circuits: list[CircuitFile], filters: dict) -> list[CircuitFile]:
    """Keep circuits whose metadata matches every filter.

    Each filter maps a metadata key to a value or a list of accepted values.
    String values are shell-style globs (``"bicycle_bivariate_*"``); numbers
    compare with a relative tolerance so ``0.001`` matches ``1e-3``.  A circuit
    without the key does not match.
    """
    return [c for c in circuits if metadata_matches(c.metadata, filters)]


def metadata_matches(meta: dict, filters: dict) -> bool:
    """Whether ``meta`` satisfies every filter -- the rule :func:`select` applies."""
    for key, wanted in filters.items():
        if key not in meta:
            return False
        options = wanted if isinstance(wanted, list) else [wanted]
        if not any(_matches(meta[key], w) for w in options):
            return False
    return True


def circuit_stats(path: Path) -> dict:
    """Detector / observable / mechanism counts of the (undecomposed) DEM."""
    circuit = stim.Circuit.from_file(path)
    dem = circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    return {
        "num_detectors": dem.num_detectors,
        "num_observables": dem.num_observables,
        "num_mechanisms": dem.num_errors,
    }


def write_manifest(folder, out=None, with_stats: bool = False) -> Path:
    """Scan ``folder`` and write a manifest of every circuit's metadata.

    Paths in the manifest are relative to the manifest's own directory, so the
    folder can be moved as a unit.  ``with_stats`` also records DEM sizes, which
    means building every DEM (~0.5 s each for the largest BB circuits).
    """
    folder = Path(folder)
    out = Path(out) if out else folder / "manifest.json"
    entries = []
    for c in discover([folder]):
        entry = {"path": os.path.relpath(c.path.resolve(), out.parent.resolve()), **c.metadata}
        if with_stats:
            entry.update(circuit_stats(c.path))
        entries.append(entry)
    with open(out, "w") as f:
        json.dump(entries, f, indent=1)
        f.write("\n")
    return out
