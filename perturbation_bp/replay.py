"""Decode saved syndromes with new decoder setups ("replay").

Two kinds of source:

* **A paired run** with ``save_shots = true``: its exact shots are decoded again
  by the new setups, and the run's own per-shot results are copied into the
  output alongside them, so new decoders are compared with the originals shot
  for shot.
* **External shots**: detection events and observable flips in any stim shot
  format (``b8``, ``01``, ``r8``, ``ptb64``, ``hits``, ``dets``), plus the DEM to
  decode with -- which may differ from the noise that produced the shots.

Observable flips are required.  Without them a correction can be checked for
validity (does it reproduce the syndrome?) but not for logical errors.

Why not sinter
--------------
Sinter generates shots until a budget is met, and workers sharing a task each
draw their own.  A fixed set of saved shots must instead be decoded exactly
once, so replay splits each source's shots into fixed chunks and decodes them
with a process pool.  Each chunk's results are written atomically as one file;
a rerun skips chunks already on disk, so a killed job resumes where it
stopped, and ``--shard i/N`` takes chunks i, i+N, ... for Slurm arrays.

Output
------
The same per-shot layout as paired mode, so ``replay-merge`` writes the same
summary.csv / stats.csv / per_shot/ / paired.csv / sub_ensembles.csv, and the
plotting scripts work unchanged.  Copied source setups come first (``s0``,
``s1``, ...), new setups after.

Seeded decoders
---------------
Relay-BP draws random memory strengths from a generator that advances with
every shot a decoder decodes, so a shot's draws depend on everything that
decoder decoded before it.  Replay therefore builds seeded decoders afresh for
every chunk, starting from :func:`chunk_seed` (the decoder's ``seed``, the
circuit and the chunk index).  Results are then reproducible for a given
``chunk_shots`` however chunks are spread over workers and shards, and no two
chunks share a random stream.  Decoders without randomness are built once per
worker and reused.

A paired run, by contrast, keeps one stream per worker, which is why the
source's own setups are copied rather than re-decoded: re-decoding them would
give statistically equivalent but not shot-for-shot identical results.

Every chunk file records a fingerprint of the exact shots it decoded.  If the
source changes afterwards (a paired run topped up and re-merged, say),
``replay-merge`` refuses rather than mis-align old results against new shots.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

import numpy as np
import stim

from .circuits import metadata_matches
from .config import SETUP_KEYS, Setup, _positive_int, load_config, parse_experiment, parse_setups
from .decoders import dem_to_matrices, is_seeded
from .ensemble import build_runner
from .paired import (PAIRED_KEY, ShotRecorder, circuit_fingerprint, circuit_key, load_batches,
                     paired_rows, shot_taskstats, sub_ensemble_rows, write_per_shot)
from .run import _ordered, _write_rows, select_circuits, write_stats_and_summary
from .sampler import undecomposed_dem

STIM_FORMATS = ("01", "b8", "r8", "ptb64", "hits", "dets")
_PER_SETUP = re.compile(r"s(\d+)_(.+)")
# Chunk files record how seeded decoders were seeded, as "rng".  Files without
# it predate per-chunk seeding: each worker then reused its decoders across
# chunks, so their random draws depended on which chunks it happened to get.
_RNG_SCHEME = "chunk"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExternalShots:
    dets: Path
    dets_format: str
    obs: Path
    obs_format: str
    dem: Path
    metadata: dict = field(hash=False)


@dataclass(frozen=True)
class ReplayConfig:
    path: Path
    name: str
    output_dir: Path
    seed: int
    source: Path | None              # a paired run directory, or None for external shots
    source_filters: dict             # metadata filters on the source's circuits
    external: list[ExternalShots]
    chunk_shots: int
    decoders: dict[str, dict]
    setups: list[Setup]

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.name

    @property
    def replay_id(self) -> str:
        """Fingerprint of the new setups; chunk files from other setups are refused."""
        blob = json.dumps([[s.name, s.setup_id] for s in self.setups])
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    @property
    def seeded(self) -> bool:
        """Whether any new setup's decoder draws random numbers (relay)."""
        return any(is_seeded(s.spec) for s in self.setups)


def load_replay_config(path) -> ReplayConfig:
    """Load a replay config.  The schema::

        [experiment]        name (required), output_dir = "results", seed = 0
        [shots]             source = "<paired run dir>" -- every other key is a
                            metadata filter on its circuits --
                            or [[shots.external]] entries; chunk_shots = 500
        [[shots.external]]  dets, obs, dem (required); dets_format, obs_format
                            (default "b8"); metadata (a table, for summaries)
        [decoders.<id>]     as in a run config
        [[setups]]          as in a run config
    """
    path = Path(path)
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    unknown = set(cfg) - {"experiment", "shots", "decoders", "setups"}
    if unknown:
        raise ValueError(f"unknown section(s) {sorted(unknown)}")
    name, output_dir, seed = parse_experiment(cfg)

    shots = cfg.get("shots")
    if not isinstance(shots, dict):
        raise ValueError("a [shots] table is required")
    shots = dict(shots)
    source = shots.pop("source", None)
    external = shots.pop("external", None)
    chunk_shots = _positive_int(shots.pop("chunk_shots", 500), "[shots] chunk_shots")
    if (source is None) == (external is None):
        raise ValueError("[shots] needs exactly one of: source = \"<paired run dir>\", "
                         "or [[shots.external]] entries")
    if external is not None and shots:
        raise ValueError(f"metadata filters {sorted(shots)} only apply to a source run")

    entries = []
    for i, e in enumerate(external or []):
        where = f"[[shots.external]] #{i + 1}"
        unknown = set(e) - {"dets", "dets_format", "obs", "obs_format", "dem", "metadata"}
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
        if "obs" not in e:
            raise ValueError(f"{where}: 'obs' is required -- the observable flips are what "
                             "logical errors are scored against")
        missing = {"dets", "dem"} - set(e)
        if missing:
            raise ValueError(f"{where}: missing {sorted(missing)}")
        for key in ("dets", "obs", "dem"):
            if not Path(e[key]).is_file():
                raise FileNotFoundError(f"{where}: {key} file not found: {e[key]}")
        for key in ("dets_format", "obs_format"):
            if e.get(key, "b8") not in STIM_FORMATS:
                raise ValueError(f"{where}: {key} must be one of {STIM_FORMATS}, got {e[key]!r}")
        meta = dict(e.get("metadata", {"circuit": Path(e["dets"]).stem}))
        clash = {*SETUP_KEYS, PAIRED_KEY} & set(meta)
        if clash:
            raise ValueError(f"{where}: metadata uses reserved key(s) {sorted(clash)}")
        entries.append(ExternalShots(Path(e["dets"]), e.get("dets_format", "b8"), Path(e["obs"]),
                                     e.get("obs_format", "b8"), Path(e["dem"]), meta))
    metas = [json.dumps(e.metadata, sort_keys=True) for e in entries]
    if len(set(metas)) < len(metas):
        raise ValueError("[[shots.external]] entries need distinct metadata, which is what "
                         "keeps their results apart")

    decoders, setups = parse_setups(cfg, seed)
    return ReplayConfig(path=path, name=name, output_dir=output_dir, seed=seed,
                        source=None if source is None else Path(source), source_filters=shots,
                        external=entries, chunk_shots=chunk_shots, decoders=decoders, setups=setups)


# --------------------------------------------------------------------------- #
# Shots
# --------------------------------------------------------------------------- #
@dataclass
class ShotGroup:
    """One circuit's (or external file's) shots, and what to decode them against."""
    meta: dict
    decode_from: tuple[str, str]   # ("circuit" | "dem", path)
    dets: np.ndarray               # packed, shape (shots, ceil(D / 8)), little-endian bits
    obs: np.ndarray                # packed, shape (shots, ceil(O / 8))
    num_detectors: int
    num_observables: int
    fingerprint: str
    source_setups: list[Setup] = field(default_factory=list)
    source_arrays: dict = field(default_factory=dict)   # their s{i}_* per-shot arrays
    source_seconds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    circuit_sha: str | None = None

    @property
    def key(self) -> str:
        return circuit_key(self.meta)

    @property
    def label(self) -> str:
        return str(self.meta.get("circuit", self.key))

    @property
    def shots(self) -> int:
        return len(self.dets)


def shots_fingerprint(dets: np.ndarray, obs: np.ndarray, num_detectors: int, num_observables: int) -> str:
    h = hashlib.sha256(f"{num_detectors},{num_observables},{len(dets)}".encode())
    h.update(np.ascontiguousarray(dets).tobytes())
    h.update(np.ascontiguousarray(obs).tobytes())
    return h.hexdigest()[:16]


def _check_width(arr: np.ndarray, bits: int, what: str, where: str) -> None:
    if arr.ndim != 2 or arr.shape[1] != math.ceil(bits / 8):
        raise ValueError(f"{where}: {what} rows hold {arr.shape[-1] * 8} bits, "
                         f"but the decoder expects {bits}")


def load_groups(cfg: ReplayConfig) -> list[ShotGroup]:
    """Every group of shots to replay, in a fixed order."""
    groups = _load_source(cfg) if cfg.source is not None else _load_external(cfg)
    if not groups:
        raise ValueError("no shots to replay (check the source and its metadata filters)")
    return sorted(groups, key=lambda g: g.key)


def _load_source(cfg: ReplayConfig) -> list[ShotGroup]:
    src_path = cfg.source / "config.toml"
    if not src_path.is_file():
        raise FileNotFoundError(f"{src_path} not found: source must be a run directory")
    src = load_config(src_path)
    if not src.paired:
        raise ValueError(f"{cfg.source} is not a paired run, so its shots were never saved")
    clash = {s.name for s in src.setups} & {s.name for s in cfg.setups}
    if clash:
        raise ValueError(f"setup name(s) {sorted(clash)} already exist in the source run; "
                         "rename the new setups so both can appear in one output")

    batches, _ = load_batches(cfg.source / "shots", src.paired_id)
    circuits = {json.dumps(c.metadata, sort_keys=True): c for c in select_circuits(src)}
    groups = []
    for circuit_json, b in batches.items():
        meta = json.loads(circuit_json)
        if not metadata_matches(meta, cfg.source_filters):
            continue
        a = b["arrays"]
        if "dets" not in a or "obs" not in a:
            raise ValueError(f"{meta.get('circuit')}: the source run has no saved shots "
                             "(it ran with save_shots = false)")
        cf = circuits.get(circuit_json)
        if cf is None:
            raise FileNotFoundError(f"no circuit matching {meta} under the source config's "
                                    f"paths {src.circuit_paths}")
        circuit = stim.Circuit.from_file(cf.path)
        if b["circuit_sha"] is None:
            print(f"note: {cf.path.name}: source predates circuit fingerprints; "
                  "matched by metadata only")
        elif circuit_fingerprint(circuit) != b["circuit_sha"]:
            raise ValueError(f"{cf.path} is not the circuit that produced the source shots "
                             "(fingerprints differ) -- has the file changed?")
        D, O = circuit.num_detectors, circuit.num_observables
        _check_width(a["dets"], D, "detection-event", cf.path.name)
        _check_width(a["obs"], O, "observable", cf.path.name)
        groups.append(ShotGroup(
            meta=meta, decode_from=("circuit", str(cf.path)), dets=a["dets"], obs=a["obs"],
            num_detectors=D, num_observables=O,
            fingerprint=shots_fingerprint(a["dets"], a["obs"], D, O),
            source_setups=list(src.setups),
            source_arrays={k: v for k, v in a.items() if _PER_SETUP.fullmatch(k)},
            source_seconds=np.asarray(b["seconds"], dtype=float),
            circuit_sha=b["circuit_sha"]))
    return groups


def _load_external(cfg: ReplayConfig) -> list[ShotGroup]:
    groups = []
    for e in cfg.external:
        dem = stim.DetectorErrorModel.from_file(e.dem)
        D, O = dem.num_detectors, dem.num_observables
        if O == 0:
            raise ValueError(f"{e.dem}: the DEM defines no logical observables, so logical "
                             "errors cannot be scored")
        dets = stim.read_shot_data_file(path=str(e.dets), format=e.dets_format,
                                        num_detectors=D, bit_packed=True)
        obs = stim.read_shot_data_file(path=str(e.obs), format=e.obs_format,
                                       num_observables=O, bit_packed=True)
        _check_width(dets, D, "detection-event", e.dets.name)
        _check_width(obs, O, "observable", e.obs.name)
        if len(dets) != len(obs):
            raise ValueError(f"{e.dets.name} has {len(dets)} shots but {e.obs.name} has {len(obs)}")
        groups.append(ShotGroup(meta=e.metadata, decode_from=("dem", str(e.dem)), dets=dets, obs=obs,
                                num_detectors=D, num_observables=O,
                                fingerprint=shots_fingerprint(dets, obs, D, O)))
    return groups


# --------------------------------------------------------------------------- #
# Chunks and workers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Chunk:
    group: int  # index into the load_groups() list
    index: int
    start: int
    stop: int


def plan_chunks(cfg: ReplayConfig, groups: list[ShotGroup]) -> list[Chunk]:
    return [Chunk(gi, ci, start, min(start + cfg.chunk_shots, g.shots))
            for gi, g in enumerate(groups)
            for ci, start in enumerate(range(0, g.shots, cfg.chunk_shots))]


def chunk_seed(seed: int, group_key: str, chunk_index: int) -> int:
    """The seed a seeded decoder (relay) starts from on one chunk.

    Distinct for every (decoder seed, circuit, chunk), and the same however the
    chunks are spread over workers and shards.
    """
    circuit = int.from_bytes(hashlib.sha256(group_key.encode()).digest()[:8], "little")
    return int(np.random.SeedSequence([seed, circuit, chunk_index]).generate_state(1, np.uint64)[0])


def _chunk_path(cfg: ReplayConfig, group: ShotGroup, chunk: Chunk) -> Path:
    return cfg.run_dir / "replay" / group.key / f"chunk-{chunk.index:06d}.npz"


def _already_done(cfg: ReplayConfig, group: ShotGroup, chunk: Chunk) -> bool:
    path = _chunk_path(cfg, group, chunk)
    if not path.exists():
        return False
    with np.load(path) as z:
        same = (str(z["replay_id"]) == cfg.replay_id
                and str(z["shots_fingerprint"]) == group.fingerprint
                and (int(z["start"]), int(z["stop"])) == (chunk.start, chunk.stop))
        rng = str(z["rng"]) if "rng" in z.files else None
    if not same:
        raise ValueError(f"{path} was written with different setups, shots or chunk size; "
                         f"use a new experiment name, or remove {cfg.run_dir / 'replay'}")
    if cfg.seeded and rng != _RNG_SCHEME:
        raise ValueError(f"{path} was decoded before per-chunk seeding, so its relay draws "
                         "depended on worker scheduling; use a new experiment name, or remove "
                         f"{cfg.run_dir / 'replay'}")
    return True


def _write_atomic(path: Path, arrays: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


_CACHE: dict = {}  # per worker process: the last group's matrices and unseeded decoders


def _decode_chunk(job: dict) -> tuple[str, int, float]:
    """Decode one chunk with every new setup and write its file.  Runs in a worker.

    Each entry of ``job["setups"]`` is ``(name, setup_id, spec, ensemble, seeded)``;
    a seeded setup's spec already carries this chunk's seed, and its decoders
    are built for this chunk alone.
    """
    key = (job["decode_from"], job["replay_id"])
    if _CACHE.get("key") != key:
        _CACHE.clear()  # one group's decoders at a time keeps memory bounded
        kind, path = job["decode_from"]
        dem = (undecomposed_dem(stim.Circuit.from_file(path)) if kind == "circuit"
               else stim.DetectorErrorModel.from_file(path))
        H, priors, obs_matrix = dem_to_matrices(dem)
        _CACHE.update(key=key, H=H, priors=priors, obs_matrix=obs_matrix,
                      unseeded={i: build_runner(H, priors, spec, ens)
                                for i, (_, _, spec, ens, seeded) in enumerate(job["setups"])
                                if not seeded})
    runners = [build_runner(_CACHE["H"], _CACHE["priors"], spec, ens) if seeded else _CACHE["unseeded"][i]
               for i, (_, _, spec, ens, seeded) in enumerate(job["setups"])]

    start = monotonic()
    dets = np.unpackbits(job["dets"], axis=1, count=job["num_detectors"], bitorder="little")
    obs = np.unpackbits(job["obs"], axis=1, count=job["num_observables"], bitorder="little").astype(bool)
    ensembles = [i for i, (_, _, _, ens, _) in enumerate(job["setups"]) if ens]
    rec = ShotRecorder(runners, ensembles, _CACHE["obs_matrix"])
    for k in range(len(dets)):
        rec.record(dets[k], obs[k])
    _write_atomic(Path(job["out"]), {
        "replay_id": np.array(job["replay_id"]),
        "shots_fingerprint": np.array(job["fingerprint"]),
        "start": np.array(job["start"]),
        "stop": np.array(job["stop"]),
        "rng": np.array(_RNG_SCHEME),
        "setups": np.array(json.dumps([name for name, *_ in job["setups"]])),
        **rec.arrays(),
    })
    return job["label"], len(dets), monotonic() - start


def run_replay(cfg: ReplayConfig, workers: int, shard: tuple[int, int] | None = None) -> None:
    """Decode every chunk not already on disk (all of them, or one shard's)."""
    groups = load_groups(cfg)
    chunks = plan_chunks(cfg, groups)
    mine = chunks if shard is None else chunks[shard[0]::shard[1]]
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    tmp = cfg.run_dir / f".config.toml.{os.getpid()}"
    shutil.copyfile(cfg.path, tmp)
    os.replace(tmp, cfg.run_dir / "config.toml")

    todo = [c for c in mine if not _already_done(cfg, groups[c.group], c)]
    where = "" if shard is None else f"shard {shard[0]}/{shard[1]}: "
    print(f"{where}{len(mine)} chunk(s), {len(mine) - len(todo)} already done, "
          f"{len(todo)} to decode with {workers} worker(s)")
    if not todo:
        return

    seeded = [is_seeded(s.spec) for s in cfg.setups]
    jobs = []
    for c in todo:
        g = groups[c.group]
        out = _chunk_path(cfg, g, c)
        out.parent.mkdir(parents=True, exist_ok=True)
        # A spec without a seed uses the constructor's default, 0 for both relays.
        setups = [(s.name, s.setup_id,
                   {**s.spec, "seed": chunk_seed(s.spec.get("seed", 0), g.key, c.index)} if sd else s.spec,
                   s.ensemble, sd)
                  for s, sd in zip(cfg.setups, seeded)]
        jobs.append({
            "decode_from": g.decode_from, "replay_id": cfg.replay_id, "setups": setups,
            "dets": g.dets[c.start:c.stop], "obs": g.obs[c.start:c.stop],
            "num_detectors": g.num_detectors, "num_observables": g.num_observables,
            "fingerprint": g.fingerprint, "start": c.start, "stop": c.stop,
            "out": str(out), "label": f"{g.label} [{c.start}:{c.stop}]",
        })

    started = monotonic()
    # spawn, not fork: worker processes must not inherit decoder state.
    with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for done, (label, n, secs) in enumerate(pool.imap_unordered(_decode_chunk, jobs), 1):
            elapsed = monotonic() - started
            eta = elapsed / done * (len(jobs) - done)
            print(f"[{done}/{len(jobs)}] {label}: {n} shot(s) in {secs:.0f} s "
                  f"(elapsed {elapsed / 60:.1f} min, ~{eta / 60:.1f} min left)", flush=True)


# --------------------------------------------------------------------------- #
# Merging
# --------------------------------------------------------------------------- #
def merge_replay(cfg: ReplayConfig) -> None:
    """Combine chunk files with the source's results; write the usual outputs."""
    groups = load_groups(cfg)
    merged: dict[str, dict] = {}
    all_setups: list[Setup] = []
    rng_schemes = set()
    for g in groups:
        parts = []
        for f in sorted((cfg.run_dir / "replay" / g.key).glob("chunk-*.npz")):
            with np.load(f) as z:
                if str(z["replay_id"]) != cfg.replay_id:
                    print(f"ignoring {f.name}: written with different setups")
                    continue
                if str(z["shots_fingerprint"]) != g.fingerprint:
                    raise ValueError(
                        f"{f} decoded different shots from the current source -- the source "
                        "changed after this replay began (topped up and re-merged?).  Replay "
                        "it into a new experiment name.")
                parts.append({k: z[k] for k in z.files})
                rng_schemes.add(str(z["rng"]) if "rng" in z.files else None)
        if not parts:
            print(f"{g.label}: nothing replayed yet")
            continue
        parts.sort(key=lambda p: int(p["start"]))
        idx = np.concatenate([np.arange(int(p["start"]), int(p["stop"])) for p in parts])
        if len(idx) < g.shots:
            print(f"{g.label}: {len(idx)} of {g.shots} shots replayed so far; "
                  "results cover those shots only")

        # Source setups keep s0 .. s{S-1}, sliced to the replayed shots; new setups follow.
        S = len(g.source_setups)
        arrays = {k: v[idx] for k, v in g.source_arrays.items()}
        for key in parts[0]:
            m = _PER_SETUP.fullmatch(key)
            if m and m[2] != "seconds":
                arrays[f"s{S + int(m[1])}_{m[2]}"] = np.concatenate([p[key] for p in parts])
        arrays["dets"], arrays["obs"] = g.dets[idx], g.obs[idx]
        # Source decode time pro-rated to the shots replayed so far.
        seconds = list(g.source_seconds * len(idx) / g.shots)
        seconds += [sum(float(p[f"s{j}_seconds"]) for p in parts) for j in range(len(cfg.setups))]

        all_setups = g.source_setups + cfg.setups
        merged[json.dumps(g.meta, sort_keys=True)] = {
            "names": [s.name for s in all_setups], "batches": len(parts),
            "seconds": np.array(seconds), "arrays": arrays, "circuit_sha": g.circuit_sha}
    if not merged:
        raise FileNotFoundError(f"no replay results under {cfg.run_dir / 'replay'}; run replay first")
    if cfg.seeded and None in rng_schemes:
        if len(rng_schemes) > 1:
            raise ValueError(f"{cfg.run_dir / 'replay'} mixes chunks decoded before and after "
                             "per-chunk seeding; re-decode into a new experiment name")
        print("note: every chunk was decoded before per-chunk seeding: relay results are valid, "
              "but depended on worker scheduling, so a rerun will not reproduce them shot for shot")

    stats = shot_taskstats(all_setups, cfg.replay_id, merged)
    write_stats_and_summary(cfg.run_dir, all_setups, stats)
    write_per_shot(merged, cfg.run_dir / "per_shot")
    written = ["summary.csv", "stats.csv", "per_shot/"]
    for name, make in (("paired.csv", paired_rows), ("sub_ensembles.csv", sub_ensemble_rows)):
        rows = [{**_ordered(meta), **row} for meta, row in make(all_setups, merged)]
        if rows:
            _write_rows(rows, cfg.run_dir / name)
            written.append(name)
    shots = sum(len(m["arrays"]["dets"]) for m in merged.values())
    print(f"merged {shots} shot(s) over {len(merged)} group(s) -> {', '.join(written)}")


def describe_replay(cfg: ReplayConfig, num_shards: int | None = None) -> str:
    groups = load_groups(cfg)
    chunks = plan_chunks(cfg, groups)
    kind = f"source run {cfg.source}" if cfg.source else f"{len(cfg.external)} external file set(s)"
    lines = [f"replay {cfg.name!r} -> {cfg.run_dir}", f"shots from {kind}:"]
    for g in groups:
        copied = f", copying {len(g.source_setups)} source setup(s)" if g.source_setups else ""
        lines.append(f"  {g.label}: {g.shots} shots, {g.num_detectors} detectors{copied}")
    lines.append(f"{len(cfg.setups)} new setup(s): {', '.join(s.name for s in cfg.setups)}")
    lines.append(f"{len(chunks)} chunk(s) of up to {cfg.chunk_shots} shots")
    if num_shards:
        sizes = [len(chunks[i::num_shards]) for i in range(num_shards)]
        lines.append(f"{num_shards} shard(s): {min(sizes)}-{max(sizes)} chunk(s) each")
    return "\n".join(lines)
