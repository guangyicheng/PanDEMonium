"""Paired mode: every setup decodes the same shots, and every shot is kept.

One sinter task per circuit.  A worker samples each shot once and passes it
through every setup in turn, so comparisons between setups are paired -- a hard
shot is hard for all of them -- and each setup's result on each shot is recorded.

Batching and files
------------------
The sampler opts out of sinter's one-second throttle (``handles_throttling``)
and decodes until ``batch_seconds`` have passed or it has done the shots sinter
asked for, whichever comes first.  Sinter asks each worker for at most its share
of the task's remaining shots, so this never overshoots ``max_shots``.

Each batch becomes one ``.npz`` file under ``<run_dir>/shots/<circuit>/``,
written under a temporary name and renamed into place *before* the batch is
reported to sinter.  So after a kill the files can only be ahead of sinter's
CSV, never behind: a batch is either complete on disk or was never counted.
Sinter redoes whatever it had not recorded -- up to one batch per worker, plus
its own reporting lag of up to two minutes -- and those shots are valid,
independent samples too.  ``merge`` therefore rebuilds every total from the
files, which are the ground truth; sinter's CSV is used only to resume and to
show progress.

Batch file contents (``s{i}`` is the i-th setup, in config order)
------------------------------------------------------------------
    setups, setup_ids, paired_id, circuit     JSON strings identifying the batch
    circuit_sha                               hash of the circuit's text (for replay)
    s{i}_iterations, s{i}_converged,
    s{i}_valid, s{i}_error                    one entry per shot
    s{i}_member_iterations, s{i}_member_valid,
    s{i}_member_converged, s{i}_member_error  (shots, members), ensembles only
    s{i}_winner                               winning member, -1 if none valid

Recording every member's outcome, not just the winner's, means any smaller
ensemble can be reconstructed afterwards: a size-k ensemble with the same seed
is exactly the first k members of a larger one (see ``sub_ensemble``).
    s{i}_seconds                              that setup's decode time, whole batch
    dets, obs                                 packed bits (little-endian), if save_shots
    num_detectors, num_observables

A shot is an error for a setup when its correction does not reproduce the
syndrome, or does but flips the wrong logical observables -- the same rule as
unpaired mode.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import secrets
import socket
from collections import Counter
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np
import sinter
import stim

from .decoders import dem_to_matrices
from .ensemble import build_runner
from .sampler import undecomposed_dem

PAIRED_DECODER = "paired"  # the sinter decoder name of every paired task
PAIRED_KEY = "paired"      # json_metadata key carrying the config's paired_id
_CHUNK = 64                # shots drawn from stim at a time within a batch


def circuit_key(meta: dict) -> str:
    """Stable, filesystem-safe directory name for one circuit's files."""
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:10]
    readable = "_".join(str(meta[k]) for k in ("code", "memory", "error_rate") if k in meta)
    readable = re.sub(r"[^A-Za-z0-9_.+\-]", "", readable)
    return f"{readable}-{digest}" if readable else digest


def stop_errors(fail: np.ndarray, rule: str, names: list[str]) -> int:
    """How many shots in a batch count towards ``max_errors``.

    ``fail`` is a (shots, setups) boolean array.  ``"every"`` counts a shot only
    when all setups failed, so stopping guarantees each setup at least
    ``max_errors`` errors.
    """
    if rule == "every":
        return int(fail.all(axis=1).sum())
    if rule == "any":
        return int(fail.any(axis=1).sum())
    if rule == "shots":
        return 0
    return int(fail[:, names.index(rule)].sum())


def circuit_fingerprint(circuit: stim.Circuit) -> str:
    """Hash of a circuit's canonical text, so a replay can prove it decodes
    against the circuit that produced the shots."""
    return hashlib.sha256(str(circuit).encode()).hexdigest()


class ShotRecorder:
    """Decodes shots with every setup and accumulates the per-shot records.

    The one place a shot is scored, shared by paired sampling and by replay so
    the two cannot drift apart.  A setup -- or an ensemble member -- fails a
    shot when its correction is invalid, or valid but flips the wrong logical
    observables.  Per-setup decode time excludes the scoring itself.
    """

    _KEYS = {"iterations": np.int64, "converged": bool, "valid": bool, "error": bool}

    def __init__(self, runners, ensembles: list[int], obs_matrix):
        self.runners = runners
        self.shots = 0
        self.seconds = np.zeros(len(runners))
        self._obs_matrix = obs_matrix
        self._cols = {key: [[] for _ in runners] for key in self._KEYS}
        self._members = {i: {"member_iterations": [], "member_valid": [], "member_converged": [],
                             "member_error": [], "winner": []}
                         for i in ensembles}

    def predict(self, correction: np.ndarray) -> np.ndarray:
        """The logical observables a correction flips."""
        return ((self._obs_matrix @ correction.astype(np.int64)) & 1).astype(bool)

    def record(self, dets: np.ndarray, obs: np.ndarray) -> None:
        """Decode one shot (detection events as uint8, observable flips as bool)."""
        for i, runner in enumerate(self.runners):
            t = perf_counter()
            d = runner.decode(dets)
            self.seconds[i] += perf_counter() - t
            self._cols["iterations"][i].append(d.iterations)
            self._cols["converged"][i].append(d.converged)
            self._cols["valid"][i].append(d.valid)
            self._cols["error"][i].append(not d.valid or not np.array_equal(self.predict(d.correction), obs))
            if i in self._members:
                m = self._members[i]
                m["member_iterations"].append(d.member_iterations)
                m["member_valid"].append(d.member_valid)
                m["member_converged"].append(d.member_converged)
                m["member_error"].append([
                    not ok or not np.array_equal(self.predict(c), obs)
                    for c, ok in zip(d.member_corrections, d.member_valid)])
                m["winner"].append(d.winner)
        self.shots += 1

    def arrays(self) -> dict:
        """Everything recorded so far, as ``s{i}_*`` arrays (see the module docstring)."""
        out = {}
        for i in range(len(self.runners)):
            for key, dtype in self._KEYS.items():
                out[f"s{i}_{key}"] = np.asarray(self._cols[key][i], dtype=dtype)
            out[f"s{i}_seconds"] = np.array(self.seconds[i])
        for i, m in self._members.items():
            out[f"s{i}_member_iterations"] = np.asarray(m["member_iterations"], dtype=np.int64)
            out[f"s{i}_member_valid"] = np.asarray(m["member_valid"], dtype=bool)
            out[f"s{i}_member_converged"] = np.asarray(m["member_converged"], dtype=bool)
            out[f"s{i}_member_error"] = np.asarray(m["member_error"], dtype=bool)
            out[f"s{i}_winner"] = np.asarray(m["winner"], dtype=np.int16)
        return out


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
class PairedSampler(sinter.Sampler):
    """Runs every setup on each shot of a task's circuit.

    Holds only plain data, so it pickles cheaply to sinter's workers; decoders
    are built per worker in :meth:`compiled_sampler_for_task`.
    """

    def __init__(self, setups: list[tuple[str, str, dict, dict | None]], *, stop_rule: str,
                 batch_seconds: float, save_shots: bool, shots_dir: str, paired_id: str):
        self.setups = setups  # (name, setup_id, decoder spec, ensemble or None)
        self.stop_rule = stop_rule
        self.batch_seconds = batch_seconds
        self.save_shots = save_shots
        self.shots_dir = shots_dir
        self.paired_id = paired_id

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        meta = {k: v for k, v in task.json_metadata.items() if k != PAIRED_KEY}
        dem = undecomposed_dem(task.circuit)
        H, priors, obs_matrix = dem_to_matrices(dem)
        runners = [build_runner(H, priors, spec, ens) for _, _, spec, ens in self.setups]
        out_dir = Path(self.shots_dir) / circuit_key(meta)
        out_dir.mkdir(parents=True, exist_ok=True)
        return _CompiledPaired(self, task.circuit, obs_matrix, runners, meta, out_dir,
                               dem.num_detectors, dem.num_observables)


class _CompiledPaired(sinter.CompiledSampler):
    def __init__(self, parent: PairedSampler, circuit: stim.Circuit, obs_matrix, runners,
                 meta: dict, out_dir: Path, num_detectors: int, num_observables: int):
        # Seeded from os.urandom: several workers (and Slurm jobs) run the same
        # task, and their shots must be independent, not duplicates.
        seed = int.from_bytes(os.urandom(8), "little") >> 1
        self._stim = circuit.compile_detector_sampler(seed=seed)
        self._p = parent
        self._obs_matrix = obs_matrix
        self._runners = runners
        self._names = [name for name, *_ in parent.setups]
        self._ensembles = [i for i, (*_, ens) in enumerate(parent.setups) if ens]
        self._meta_json = json.dumps(meta, sort_keys=True)
        self._circuit_sha = circuit_fingerprint(circuit)
        self._out_dir = out_dir
        self._num_detectors = num_detectors
        self._num_observables = num_observables
        self._batches = 0

    def handles_throttling(self) -> bool:
        # We size our own batches by time; see the module docstring.
        return True

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        start = monotonic()
        rec = ShotRecorder(self._runners, self._ensembles, self._obs_matrix)
        kept_dets, kept_obs = [], []

        while rec.shots < suggested_shots:
            chunk = min(_CHUNK, suggested_shots - rec.shots)
            dets, obs = self._stim.sample(chunk, separate_observables=True)
            dets = dets.astype(np.uint8)
            for k in range(chunk):
                rec.record(dets[k], obs[k])
                kept_dets.append(dets[k])
                kept_obs.append(obs[k])
                if monotonic() - start >= self._p.batch_seconds:
                    break
            if monotonic() - start >= self._p.batch_seconds:
                break  # any undecoded shots left in the chunk are simply unused

        arrays = {
            "setups": np.array(json.dumps(self._names)),
            "setup_ids": np.array(json.dumps([sid for _, sid, *_ in self._p.setups])),
            "paired_id": np.array(self._p.paired_id),
            "circuit": np.array(self._meta_json),
            "circuit_sha": np.array(self._circuit_sha),
            "num_detectors": np.array(self._num_detectors),
            "num_observables": np.array(self._num_observables),
            **rec.arrays(),
        }
        num_setups = len(self._runners)
        n = rec.shots
        if self._p.save_shots:
            arrays["dets"] = np.packbits(np.asarray(kept_dets, dtype=bool), axis=1, bitorder="little")
            arrays["obs"] = np.packbits(np.asarray(kept_obs, dtype=bool), axis=1, bitorder="little")

        # On disk before sinter hears about it: see "Batching and files" above.
        self._write(arrays)

        fail = np.stack([arrays[f"s{i}_error"] for i in range(num_setups)], axis=1)
        counts = Counter()
        for i, name in enumerate(self._names):
            counts[f"{name}:errors"] += int(arrays[f"s{i}_error"].sum())
            counts[f"{name}:iterations"] += int(arrays[f"s{i}_iterations"].sum())
            counts[f"{name}:converged"] += int(arrays[f"s{i}_converged"].sum())
            counts[f"{name}:valid"] += int(arrays[f"s{i}_valid"].sum())
        return sinter.AnonTaskStats(
            shots=n,
            errors=stop_errors(fail, self._p.stop_rule, self._names),
            seconds=monotonic() - start,
            custom_counts=counts,
        )

    def _write(self, arrays: dict) -> None:
        """Write a batch file atomically: it either exists complete or not at all."""
        self._batches += 1
        name = (f"batch-{socket.gethostname()}-{os.getpid()}-{self._batches:06d}-"
                f"{secrets.token_hex(3)}.npz")
        final = self._out_dir / name
        tmp = self._out_dir / f".{name}.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)


# --------------------------------------------------------------------------- #
# Reading back (used by merge)
# --------------------------------------------------------------------------- #
_PER_SHOT = ("iterations", "converged", "valid", "error", "member_iterations",
             "member_valid", "member_converged", "member_error", "winner")
_PER_SHOT_RE = re.compile(rf"s\d+_({'|'.join(_PER_SHOT)})|dets|obs")


def load_batches(shots_dir: Path, paired_id: str) -> tuple[dict, int]:
    """Every batch file for this config, concatenated per circuit.

    Returns ``({circuit_json: group}, ignored)`` where ``ignored`` counts files
    written under a different ``paired_id`` -- i.e. before the setups changed.
    Each group holds the setup ``names``, per-setup total ``seconds``, the number
    of ``batches``, and ``arrays``: every per-shot array, concatenated.
    """
    raw: dict[str, dict] = {}
    ignored = 0
    for path in sorted(shots_dir.glob("*/batch-*.npz")):
        with np.load(path) as z:
            if str(z["paired_id"]) != paired_id:
                ignored += 1
                continue
            circuit = str(z["circuit"])
            names = json.loads(str(z["setups"]))
            g = raw.setdefault(circuit, {"names": names, "parts": [], "batches": 0,
                                         "seconds": np.zeros(len(names)), "shas": set()})
            if "circuit_sha" in z.files:  # absent in files from before it was recorded
                g["shas"].add(str(z["circuit_sha"]))
            per_shot = {k: z[k] for k in z.files if _PER_SHOT_RE.fullmatch(k)}
            g["parts"].append(per_shot)
            g["seconds"] += [float(z[f"s{i}_seconds"]) for i in range(len(names))]
            g["batches"] += 1

    groups = {}
    for circuit, g in raw.items():
        # Only arrays every file has.  Files can legitimately differ -- save_shots
        # toggled between a run and its top-up, or files written before
        # per-member errors were recorded -- and concatenating an array some
        # files lack would silently misalign it against the shots.
        common = set.intersection(*(set(p) for p in g["parts"]))
        dropped = set().union(*(set(p) for p in g["parts"])) - common
        if dropped:
            print(f"note: {sorted(dropped)} missing from some batch files for "
                  f"{json.loads(circuit).get('circuit', circuit)}; left out of the merge")
        arrays = {k: np.concatenate([p[k] for p in g["parts"]]) for k in common}
        if len(g["shas"]) > 1:
            raise ValueError(
                f"batch files for {json.loads(circuit).get('circuit', circuit)} come from "
                f"{len(g['shas'])} different circuits with the same metadata -- the circuit "
                "file changed between runs; these shots cannot be pooled")
        groups[circuit] = {"names": g["names"], "batches": g["batches"],
                           "seconds": g["seconds"], "arrays": arrays,
                           "circuit_sha": next(iter(g["shas"]), None)}
    return groups, ignored


def sub_ensemble(arrays: dict, i: int, k: int) -> dict:
    """Per-shot results of the first ``k`` members of setup ``i``'s ensemble.

    A size-k ensemble with the same seed *is* the first k members of a larger
    one (``ensemble.perturbation_directions``), so this reconstructs it exactly
    by applying ``PerturbationEnsemble.decode``'s rule to those members: the
    valid member with the fewest iterations wins, ties to the lowest index;
    with no valid member the shot is an error at the minimum iteration count.
    ``work`` is the iterations summed over the k members.
    """
    it = arrays[f"s{i}_member_iterations"][:, :k]
    valid = arrays[f"s{i}_member_valid"][:, :k]
    err = arrays[f"s{i}_member_error"][:, :k]
    shot = np.arange(len(it))
    any_valid = valid.any(axis=1)
    pick = np.where(valid, it, np.iinfo(np.int64).max).argmin(axis=1)
    return {
        "winner": np.where(any_valid, pick, -1),
        "iterations": np.where(any_valid, it[shot, pick], it.min(axis=1)),
        "valid": any_valid,
        "converged": arrays[f"s{i}_member_converged"][:, :k].any(axis=1),
        "error": np.where(any_valid, err[shot, pick], True),
        "work": it.sum(axis=1),
    }


def sub_ensemble_rows(setups, groups: dict) -> list[tuple[dict, dict]]:
    """Every ensemble reconstructed at every size from 1 to its full size.

    Returns ``(circuit metadata, row)`` pairs, columns named as in summary.csv.
    The full-size row reproduces the setup's own summary.  Skipped for setups
    whose files predate per-member error recording.
    """
    rows = []
    for circuit_json, g in groups.items():
        meta = json.loads(circuit_json)
        a = g["arrays"]
        for i, s in enumerate(setups):
            if not s.ensemble or f"s{i}_member_error" not in a or f"s{i}_member_converged" not in a:
                continue
            n = len(a[f"s{i}_iterations"])
            for k in range(1, s.ensemble["size"] + 1):
                r = sub_ensemble(a, i, k)
                rows.append((meta, {
                    "setup": s.name,
                    "members": k,
                    "shots": n,
                    "errors": int(r["error"].sum()),
                    "logical_error_rate": r["error"].mean() if n else float("nan"),
                    "converged_rate": r["converged"].mean() if n else float("nan"),
                    "valid_rate": r["valid"].mean() if n else float("nan"),
                    "mean_iterations": r["iterations"].mean() if n else float("nan"),
                    "mean_member_iterations": r["work"].mean() if n else float("nan"),
                }))
    return rows


def shot_taskstats(setups, paired_id: str, groups: dict) -> list[sinter.TaskStats]:
    """One sinter row per (circuit, setup), rebuilt entirely from the files.

    Same ``decoder`` and ``json_metadata`` shape as unpaired mode, so summaries,
    ``sinter plot`` and the plotting scripts treat both modes alike.  ``seconds``
    is each setup's own decode time; the shared stim sampling is not attributed.
    """
    out = []
    for circuit_json, g in groups.items():
        meta = json.loads(circuit_json)
        a = g["arrays"]
        for i, s in enumerate(setups):
            counts = Counter(iterations=int(a[f"s{i}_iterations"].sum()),
                             converged=int(a[f"s{i}_converged"].sum()),
                             valid=int(a[f"s{i}_valid"].sum()))
            if s.ensemble:
                m = a[f"s{i}_member_iterations"]
                counts["member_iterations"] = int(m.sum())
                counts["member_iterations_max"] = int(m.max(axis=1).sum()) if len(m) else 0
            strong_id = hashlib.sha256(json.dumps(
                [paired_id, meta, s.name, s.setup_id], sort_keys=True).encode()).hexdigest()
            out.append(sinter.TaskStats(
                strong_id=strong_id,
                decoder=s.name,
                json_metadata={**meta, **s.metadata()},
                shots=len(a[f"s{i}_iterations"]),
                errors=int(a[f"s{i}_error"].sum()),
                discards=0,
                seconds=float(g["seconds"][i]),
                custom_counts=counts,
            ))
    return out


def paired_rows(setups, groups: dict) -> list[tuple[dict, dict]]:
    """Paired comparisons for every pair of setups on every circuit.

    Returns ``(circuit metadata, row)`` pairs.  Per pair:

    * error rates compared with an exact McNemar test, which uses only the shots
      where exactly one of the two failed -- far more sensitive than comparing
      two independent error counts;
    * the mean per-shot iteration difference (b - a), with a 95% interval from
      the per-shot differences (normal approximation).
    """
    from scipy.stats import binomtest

    rows = []
    for circuit_json, g in groups.items():
        meta = json.loads(circuit_json)
        a = g["arrays"]
        for i, j in itertools.combinations(range(len(setups)), 2):
            ei, ej = a[f"s{i}_error"], a[f"s{j}_error"]
            only_i, only_j = int((ei & ~ej).sum()), int((ej & ~ei).sum())
            discordant = only_i + only_j
            p = binomtest(only_i, discordant, 0.5).pvalue if discordant else 1.0
            ii = a[f"s{i}_iterations"].astype(float)
            ij = a[f"s{j}_iterations"].astype(float)
            diff = ij - ii
            n = len(diff)
            se = diff.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
            rows.append((meta, {
                "setup_a": setups[i].name,
                "setup_b": setups[j].name,
                "shots": n,
                "errors_a": int(ei.sum()),
                "errors_b": int(ej.sum()),
                "both_failed": int((ei & ej).sum()),
                "only_a_failed": only_i,
                "only_b_failed": only_j,
                "mcnemar_p": p,
                "mean_iterations_a": ii.mean() if n else float("nan"),
                "mean_iterations_b": ij.mean() if n else float("nan"),
                "mean_iteration_diff": diff.mean() if n else float("nan"),
                "diff_ci95_low": diff.mean() - 1.96 * se if n else float("nan"),
                "diff_ci95_high": diff.mean() + 1.96 * se if n else float("nan"),
            }))
    return rows


def write_per_shot(groups: dict, out_dir: Path) -> None:
    """One compressed file per circuit with every shot, aligned across setups."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for circuit_json, g in groups.items():
        extra = {"circuit_sha": np.array(g["circuit_sha"])} if g.get("circuit_sha") else {}
        np.savez_compressed(out_dir / f"{circuit_key(json.loads(circuit_json))}.npz",
                            setups=np.array(json.dumps(g["names"])),
                            circuit=np.array(circuit_json), **extra, **g["arrays"])
