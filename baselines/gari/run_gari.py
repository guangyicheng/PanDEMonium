"""GARI-NMS as a baseline: decode a paired run's saved shots with it.

GARI-NMS (Maan, Garcia-Herrero, Paler, Savin, arXiv:2510.14060) is normalized
min-sum on an augmented decoding graph that removes the 4-cycles Y-type errors
create, run as an ensemble of randomized serial schedules.  This script runs the
authors' code (https://github.com/astra-decoders/gari-nms, cloned next to this
repo) on the exact shots a paired run saved, and writes the usual outputs with
the source run's setups copied alongside -- so GARI is compared with them shot
for shot, as ``replay`` does for perturbation_bp's own backends.

    make -C baselines/gari                                   # build the decoder once
    python baselines/gari/run_gari.py results/relay_ler/bb72_ler_p0.003
    python baselines/gari/run_gari.py SOURCE --limit 2000 --out DIR      # a pilot

Output, in ``results/gari/<source run name>/`` unless ``--out`` says otherwise:
summary.csv, stats.csv, paired.csv, sub_ensembles.csv and per_shot/ as after a
replay-merge, covering the decodes that have covered every shot any decode has
(one still running is named and left out until it catches up), plus

* ``chunks/<circuit>/<setup>/chunk-*.npz`` -- per-shot GARI results, the
  ground truth.  A rerun skips chunks already there, so a killed job resumes,
  and adding an entry to ``DECODES`` or ``PERTURBED`` decodes only that entry.
* ``graphs/<circuit>.npz`` -- GARI's decoding graph, cached (building it is the
  slow part on large circuits).
* ``gari.json`` -- the settings and the gari-nms commit used.

This is not a perturbation_bp backend: GARI needs the detectors' X/Z labels and
the observables to build its graph, decodes only the memory basis, and reports a
logical prediction rather than a correction over the DEM's mechanisms.

Theirs, used unchanged
----------------------
* the graph: ``det_and_err_encoding`` and ``build_Hcols_Hrows`` from
  ``helper_functions.py``, applied to their DEM conversion;
* priors, LLRs and the +-1 syndrome encoding, as in ``stim_batched_data_v2.py``;
* the batched ensemble decoder in ``my_decoders/hbp_decoder_v2.c``, with its
  per-member seeds and its selection rule.

Ours: reading the saved shots; ``variant="ibm"`` -- their driver hardcodes
``"zurich"``, the detector layout of the circuits they generate themselves,
while these are relay-bp's IBM circuits, the family of their d = 12 "ibm" data;
and the scoring below.

Scoring
-------
Like their driver, this handles Z-memory circuits only.  With early stopping
(the paper's setting) a member converges once the *Z* detectors are explained;
the X detectors only shape the graph.  Each decode gives one row:
error = no member converged, or wrong observables.  The analogue of
perturbation_bp's rule, so these rows compare directly with the source run's
setups; ``valid`` = converged.  The source setups are held to a little more:
their corrections must explain the X detectors too.

GARI's own scoring, as in their data, counts only wrong observables, a shot on
which no member converged predicting "no flip".  It differs only on such shots
with no observable flipped; the run log prints both counts.  The chunk files keep
``converged`` and ``wrong`` per shot, so either rule can be merged from them.

``iterations`` counts the serial sweeps run by the winning member (by every
member, when none converged).  The C code returns a 0-based index, so this is
that index + 1, and the ``avg_itr`` in their data is one less.  ``seconds`` is
wall time times OpenMP threads, an upper bound on core-seconds.

Perturbed priors
----------------
``PERTURBED`` holds ensembles of perturbed priors on GARI's graph, in place of
GARI's randomized schedules.  Member j is their decoder run alone -- an ensemble
of one, so every member keeps the schedule of ``gari`` -- on priors
``clip(p + perturb_size * u_j)``, with u_j drawn per DEM mechanism exactly as
perturbation_bp draws it.  Their DEM conversion lists the mechanisms in
perturbation_bp's order, so member j sees the priors member j of a
perturbation_bp ensemble with the same seed sees.  The winner is perturbation_bp's
too (``paired.sub_ensemble``): the converged member with the fewest iterations,
ties to the lower index; sub_ensembles.csv has every smaller ensemble.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import stim

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from perturbation_bp.config import Setup, _perturb_dist  # noqa: E402
from perturbation_bp.ensemble import perturbation_directions  # noqa: E402
from perturbation_bp.paired import (circuit_fingerprint, paired_rows, shot_taskstats, sub_ensemble,  # noqa: E402
                                    sub_ensemble_rows, write_per_shot)
from perturbation_bp.replay import ReplayConfig, ShotGroup, _write_atomic, load_groups  # noqa: E402
from perturbation_bp.run import _ordered, _write_rows, write_stats_and_summary  # noqa: E402

# The paper's settings, from gari-nms's data/final.  Their decoder names read
# HBP_etB_corr_big_sr_{max_iter}_{alpha}_{seed}_{prior_type}_{schedule}_et1[_en{size}_{selection}].
#   prior_type  0: the aggregated variables start at LLR 0; 2: at their summed priors
#   schedule    0: all checks; 1: bottom, then X+Z; 2: bottom, then X, then Z; 3: bottom, Z, X
#   selection   "i": scanning members in order, any converged member with no more
#               iterations than the fewest seen so far is a candidate, and the
#               lowest-weight candidate wins (so not always the fewest iterations);
#               "w": lowest weight among converged members
# alpha = 0.9921875 is what they used on these IBM circuits (0.96875 on their own).
# Each entry is its own run of their ensemble.  Their member seeds depend on the
# ensemble size (seed * size + max_iter * j), so a smaller ensemble is not a
# prefix of a larger one: each size draws its own random schedules.
COMMON = {"max_iter": 400, "seed": 1, "prior_type": 0, "schedule": 2,
          "early_stopping": True, "selection": "i"}
DECODES = {
    "gari": {"ensemble_size": 1, "alpha": 0.9921875},
    "gari_ens2": {"ensemble_size": 2, "alpha": 0.9921875},
    "gari_ens4": {"ensemble_size": 4, "alpha": 0.9921875},
    "gari_ens8": {"ensemble_size": 8, "alpha": 0.9921875},
    "gari_ens16": {"ensemble_size": 16, "alpha": 0.9921875},
    "gari_ens24": {"ensemble_size": 24, "alpha": 0.9921875},
}

# Perturbed-prior ensembles (see "Perturbed priors" above).  perturb_seed seeds
# the directions; perturb_dist / perturb_range may be given as in a run config.
# This one perturbs as relay_nconv5_ens8_1e-4 in configs/bb72_ler does: 8
# members, delta = 1e-4, seed 1, U(-1, 1).
PERTURBED = {
    "gari_pert8_1e-4": {"members": 8, "perturb_size": 1e-4, "perturb_seed": 1, "alpha": 0.9921875},
}


def decode_params(name: str) -> dict:
    return {**COMMON, **(DECODES[name] if name in DECODES else PERTURBED[name])}


def perturbation(params: dict) -> dict:
    """The ensemble dict perturbation_bp's config builds for these settings."""
    dist = _perturb_dist({k: params[k] for k in ("perturb_dist", "perturb_range") if k in params},
                         "PERTURBED")
    ensemble = {"size": params["members"], "perturb_size": float(params["perturb_size"]),
                "seed": params["perturb_seed"]}
    if dist is not None:
        ensemble["dist"] = dist
    return ensemble


def params_id(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


def gari_setups(names) -> list[Setup]:
    """One row per decode in ``names``, in table order; see the module docstring."""
    return [Setup(name=name, decoder=name, spec={"backend": "gari-nms", **decode_params(name)},
                  ensemble=perturbation(decode_params(name)) if name in PERTURBED else None)
            for name in [*DECODES, *PERTURBED] if name in names]


# --------------------------------------------------------------------------- #
# GARI's graph
# --------------------------------------------------------------------------- #
def build_graph(circuit: stim.Circuit) -> dict:
    """GARI's decoding graph for one circuit, built as their driver builds it."""
    from helper_functions import build_Hcols_Hrows, det_and_err_encoding
    from ldpc.ckt_noise.dem_matrices import detector_error_model_to_check_matrices

    dem = circuit.detector_error_model(decompose_errors=False, flatten_loops=True,
                                       ignore_decomposition_failures=True)
    mats = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
    # The first argument only picks a branch: any even value takes the one that
    # honours `variant`, and nothing else in that branch reads it.
    enc = det_and_err_encoding(0, mats, circuit, variant="ibm")

    m, n = mats.check_matrix.shape
    mx, nx = enc.dx.shape
    nz = enc.dz.shape[1]
    ny = len(enc.i_hy_only)
    if nx + nz + ny != n:
        raise ValueError(f"{n - nx - nz - ny} mechanism(s) flip no detector; GARI's priors "
                         "layout assumes every mechanism flips at least one")

    priors = mats.priors
    priors_ab = np.zeros(nx + nz)
    for i in range(nx):
        priors_ab[i] = np.sum(priors[np.where(enc.i_dx_in_hx == i)[0]])
    for i in range(nz):
        priors_ab[nx + i] = np.sum(priors[np.where(enc.i_dz_in_hz == i)[0]])

    Hcols, Hrows = build_Hcols_Hrows(enc.big_matrix.toarray())
    l = mats.observables_matrix.toarray().astype(np.int8)
    return {
        "Hrows": np.ascontiguousarray(Hrows, dtype=np.int32),
        "Hcols": np.ascontiguousarray(Hcols, dtype=np.int32),
        "x_dets": np.where(enc.det_index == 1)[0],     # rows 0 .. mx-1 of the graph
        "z_dets": np.where(enc.det_index == 3)[0],     # rows mx .. m-1
        "m": m, "mx": mx, "nx": nx, "nz": nz,
        "priors_ab": priors_ab,
        # The original mechanisms, in the graph's column order after the nx + nz
        # aggregated variables.
        "priors_tail": np.concatenate([priors[enc.i_hx_only], priors[enc.i_hz_only],
                                       priors[enc.i_hy_only]]),
        "dz": np.ascontiguousarray(enc.dz, dtype=np.int8),
        "l_dz": np.ascontiguousarray(l[:, enc.i_hz_only]),
        **{f"check_{k}": v for k, v in graph_checks(mats, enc, l).items()},
    }


def graph_checks(mats, enc, l) -> dict:
    """Counts of cases GARI's construction does not represent faithfully.

    * ``y_without_x_twin`` / ``y_without_z_twin``: Y-type mechanisms whose
      X (Z) detector pattern matches no X-only (Z-only) mechanism.  GARI wires
      each Y mechanism to such a twin; with none, ``det_and_err_encoding`` writes
      it to the graph's last row (index -1) instead.
    * ``y_obs_differs``: Y mechanisms flipping different observables than their
      Z-only twin -- GARI reads the logical off the twins.
    * ``obs_on_x_only``: X-only mechanisms (Z errors) flipping a Z observable,
      which GARI's readout ignores.
    * ``dup_x`` / ``dup_z``: X-only (Z-only) mechanisms sharing a detector
      pattern.  Harmless except in the selection weights: later duplicates get
      prior 0 there, i.e. infinite LLR, exactly as in their driver.
    """
    h = mats.check_matrix.toarray().astype(np.uint8)
    hxT = np.ascontiguousarray(h[enc.det_index == 1].T)
    hzT = np.ascontiguousarray(h[enc.det_index == 3].T)
    first_x, first_z = {}, {}
    for j, c in enumerate(enc.i_hx_only):
        first_x.setdefault(hxT[c].tobytes(), j)
    for j, c in enumerate(enc.i_hz_only):
        first_z.setdefault(hzT[c].tobytes(), j)
    twin_z = [first_z.get(hzT[c].tobytes(), -1) for c in enc.i_hy_only]
    return {
        "y_without_x_twin": sum(hxT[c].tobytes() not in first_x for c in enc.i_hy_only),
        "y_without_z_twin": sum(t < 0 for t in twin_z),
        "y_obs_differs": sum(not np.array_equal(l[:, c], l[:, enc.i_hz_only[t]])
                             for c, t in zip(enc.i_hy_only, twin_z) if t >= 0),
        "obs_on_x_only": int(l[:, enc.i_hx_only].any(axis=0).sum()),
        "dup_x": len(enc.i_hx_only) - len(first_x),
        "dup_z": len(enc.i_hz_only) - len(first_z),
    }


def load_graph(group: ShotGroup, cache: Path) -> dict:
    """The cached graph for ``group``'s circuit, building it if absent or stale."""
    kind, path = group.decode_from
    circuit = stim.Circuit.from_file(path)
    if group.meta.get("memory") != "Z":
        raise ValueError(f"{group.label}: GARI's decoder handles Z-memory circuits only "
                         f"(memory = {group.meta.get('memory')!r})")
    sha = circuit_fingerprint(circuit)
    file = cache / f"{group.key}.npz"
    if file.exists():
        with np.load(file) as z:
            if str(z["circuit_sha"]) == sha:
                return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    print(f"{group.label}: building GARI's graph (slow on large circuits; cached after)", flush=True)
    t = perf_counter()
    g = build_graph(circuit)
    cache.mkdir(parents=True, exist_ok=True)
    _write_atomic(file, {**g, "circuit_sha": np.array(sha)})
    print(f"  {perf_counter() - t:.0f} s: {g['Hrows'].shape[0]} checks x {g['Hcols'].shape[0]} variables; "
          + ", ".join(f"{k[6:]} {g[k]}" for k in g if k.startswith("check_")), flush=True)
    for k in ("check_y_without_x_twin", "check_y_without_z_twin", "check_y_obs_differs", "check_obs_on_x_only"):
        if g[k]:
            print(f"  WARNING: {k[6:]} = {g[k]}; see graph_checks", flush=True)
    return g


# --------------------------------------------------------------------------- #
# The C decoder
# --------------------------------------------------------------------------- #
class Gari:
    """ctypes binding of their batched ensemble decoder (signature as in
    ``my_decoders/hbplib_wrapper_v2.py``, which loads a fixed relative path and
    so cannot be imported from here)."""

    def __init__(self, path: Path):
        lib = ctypes.CDLL(str(path))
        P, i = ctypes.POINTER, ctypes.c_int
        self.fn = lib.ldpc_dec_msaa_quantum_serial_big_matrix_c_ensemble_batched_ler
        self.fn.argtypes = [
            P(ctypes.c_double), P(ctypes.c_double), i, i, i,     # llr, llr_ab, batch, N, Nloop
            P(i), i, i, P(i), i, i,                              # Hrows, Hcols (+ shapes)
            ctypes.c_double, P(ctypes.c_int8),                   # alpha, syndromes
            i, i, i, i, i, i,                                    # seed, m, mx, schedule, early stop, threads
            i, ctypes.c_char,                                    # ensemble size, selection
            i, i, i, i,                                          # nx, nz, mx, m
            P(ctypes.c_int8), i, i, P(ctypes.c_int8), i, i,      # dz, l_dz (+ shapes)
            P(ctypes.c_int8), P(i),                              # outputs
        ]
        self.fn.restype = None
        # Built with OpenMP iff its runtime came along (the shim defines nothing).
        self.openmp = hasattr(lib, "omp_get_max_threads")

    def decode(self, g: dict, params: dict, syndromes: np.ndarray, threads: int, tail=None):
        """Logical predictions (shots x observables) and raw 0-based loop indices.

        ``tail`` replaces the graph's mechanism priors, ``priors_tail``."""
        tail = g["priors_tail"] if tail is None else tail
        nxz = g["nx"] + g["nz"]
        head = {0: np.full(nxz, 0.5), 2: g["priors_ab"]}[params["prior_type"]]
        priors = np.concatenate([head, tail])
        with np.errstate(divide="ignore"):  # duplicate columns: prior 0 -> LLR inf, as theirs
            llr = np.ascontiguousarray(np.log((1 - priors) / priors))
            llr_ab = np.ascontiguousarray(np.log((1 - g["priors_ab"]) / g["priors_ab"]))
        shots = len(syndromes)
        logical = np.zeros((shots, g["l_dz"].shape[0]), dtype=np.int8)
        loops = np.full(shots, -1, dtype=np.int32)
        ptr = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))  # noqa: E731
        Hrows, Hcols, dz, l_dz = g["Hrows"], g["Hcols"], g["dz"], g["l_dz"]
        self.fn(ptr(llr, ctypes.c_double), ptr(llr_ab, ctypes.c_double), shots, len(llr),
                params["max_iter"],
                ptr(Hrows, ctypes.c_int), *Hrows.shape, ptr(Hcols, ctypes.c_int), *Hcols.shape,
                params["alpha"], ptr(syndromes, ctypes.c_int8),
                params["seed"], g["m"], g["mx"], params["schedule"],
                int(params["early_stopping"]), threads,
                params["ensemble_size"], params["selection"].encode(),
                g["nx"], g["nz"], g["mx"], g["m"],
                ptr(dz, ctypes.c_int8), *dz.shape, ptr(l_dz, ctypes.c_int8), *l_dz.shape,
                ptr(logical, ctypes.c_int8), ptr(loops, ctypes.c_int))
        # The C code validates its inputs and returns early -- printing, not
        # raising -- when they fail; untouched outputs would read as instant
        # convergence, so refuse them.
        if (loops < 0).any():
            raise RuntimeError("GARI decoder returned without decoding (see its ERROR output above)")
        return logical, loops


def _shots(g: dict, group: ShotGroup, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Their syndromes for shots start .. stop, and the observable flips."""
    dets = np.unpackbits(group.dets[start:stop], axis=1, count=group.num_detectors,
                         bitorder="little").astype(np.int8)
    obs = np.unpackbits(group.obs[start:stop], axis=1, count=group.num_observables,
                        bitorder="little").astype(bool)
    # Their layout: X detectors, Z detectors, then the equality checks (syndrome
    # 0); +-1 encoding, 1 meaning satisfied.
    syn = np.ones((stop - start, g["Hrows"].shape[0]), dtype=np.int8)
    syn[:, :g["mx"]] = 1 - 2 * dets[:, g["x_dets"]]
    syn[:, g["mx"]:g["m"]] = 1 - 2 * dets[:, g["z_dets"]]
    return syn, obs


def _header(params: dict, group: ShotGroup, start: int, stop: int) -> dict:
    return {
        "params_id": np.array(params_id(params)),
        "params": np.array(json.dumps(params, sort_keys=True)),
        "shots_fingerprint": np.array(group.fingerprint),
        "start": np.array(start), "stop": np.array(stop),
    }


def decode_chunk(gari: Gari, g: dict, group: ShotGroup, start: int, stop: int,
                 name: str, threads: int) -> dict:
    params = decode_params(name)
    syn, obs = _shots(g, group, start, stop)
    t = perf_counter()
    logical, loops = gari.decode(g, params, syn, threads)
    seconds = perf_counter() - t
    return {
        **_header(params, group, start, stop),
        "iterations": loops.astype(np.int64) + 1,
        "converged": loops < params["max_iter"],   # the C code's own test
        "wrong": (logical.astype(bool) != obs).any(axis=1),
        "seconds": np.array(seconds * (threads if gari.openmp else 1)),
    }


def dem_order(circuit_path: str, g: dict) -> tuple[np.ndarray, np.ndarray]:
    """GARI's mechanism columns as indices into the DEM, and the graph's priors in DEM order.

    ``det_and_err_encoding`` orders the mechanisms X-only, Z-only, then Y, each
    ascending; rebuilt here from the DEM and the graph's detector labels, and
    checked against the graph's priors.  Perturbation directions index the DEM's
    mechanisms, as in perturbation_bp.  The priors are the graph's own, so a zero
    perturbation reproduces ``gari`` exactly.
    """
    from ldpc.ckt_noise.dem_matrices import detector_error_model_to_check_matrices

    dem = stim.Circuit.from_file(circuit_path).detector_error_model(
        decompose_errors=False, flatten_loops=True, ignore_decomposition_failures=True)
    mats = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
    H = mats.check_matrix.tocsr()
    on_x = np.asarray(H[g["x_dets"]].sum(axis=0)).ravel() > 0
    on_z = np.asarray(H[g["z_dets"]].sum(axis=0)).ravel() > 0
    perm = np.concatenate([np.flatnonzero(on_x & ~on_z), np.flatnonzero(on_z & ~on_x),
                           np.flatnonzero(on_x & on_z)])
    # Not exact: Stim's priors can differ in the last bits between machines.
    if len(perm) != H.shape[1] or not np.allclose(mats.priors[perm], g["priors_tail"], rtol=1e-9, atol=0):
        raise ValueError("cannot match GARI's graph columns to the DEM's mechanisms")
    base = np.empty(len(perm))
    base[perm] = g["priors_tail"]
    return perm, base


def decode_chunk_perturbed(gari: Gari, g: dict, group: ShotGroup, start: int, stop: int,
                           name: str, threads: int, perm: np.ndarray, base: np.ndarray) -> dict:
    """Every member alone on its perturbed priors; the selection happens at merge."""
    params = decode_params(name)
    ensemble = perturbation(params)
    syn, obs = _shots(g, group, start, stop)
    single = {**params, "ensemble_size": 1}   # one member, with the schedule of `gari`
    K = ensemble["size"]
    loops = np.empty((stop - start, K), dtype=np.int32)
    wrong = np.empty((stop - start, K), dtype=bool)
    seconds = np.zeros(K)
    # As PerturbationEnsemble builds its members, then into GARI's column order.
    directions = perturbation_directions(len(base), K, ensemble["seed"], ensemble.get("dist"))
    for j, u in enumerate(directions):
        tail = np.ascontiguousarray(np.clip(base + ensemble["perturb_size"] * u, 1e-12, 1 - 1e-12)[perm])
        t = perf_counter()
        logical, loops[:, j] = gari.decode(g, single, syn, threads, tail=tail)
        seconds[j] = (perf_counter() - t) * (threads if gari.openmp else 1)
        wrong[:, j] = (logical.astype(bool) != obs).any(axis=1)
    return {
        **_header(params, group, start, stop),
        "member_iterations": loops.astype(np.int64) + 1,
        "member_converged": loops < params["max_iter"],
        "member_wrong": wrong,
        "member_seconds": seconds,
    }


def ensemble_arrays(chunks: list[dict], i: int, size: int) -> dict:
    """A perturbed ensemble as setup ``i``'s per-shot arrays: its members', and
    the winner's by perturbation_bp's own rule (``paired.sub_ensemble``).  A
    member is valid when it converges, as for every GARI row."""
    converged = np.concatenate([c["member_converged"] for c in chunks])
    a = {f"s{i}_member_iterations": np.concatenate([c["member_iterations"] for c in chunks]),
         f"s{i}_member_converged": converged,
         f"s{i}_member_valid": converged,
         f"s{i}_member_error": ~converged | np.concatenate([c["member_wrong"] for c in chunks])}
    r = sub_ensemble(a, i, size)
    return {**a, f"s{i}_iterations": r["iterations"], f"s{i}_converged": r["converged"],
            f"s{i}_valid": r["valid"], f"s{i}_error": r["error"],
            f"s{i}_winner": r["winner"].astype(np.int16)}


# --------------------------------------------------------------------------- #
# Run and merge
# --------------------------------------------------------------------------- #
def chunk_dir(out: Path, group: ShotGroup, name: str) -> Path:
    return out / "chunks" / group.key / name


def run(cfg: ReplayConfig, groups: list[ShotGroup], gari: Gari, out: Path,
        limit: int | None, threads: int) -> None:
    for group in groups:
        g = load_graph(group, out / "graphs")
        if g["m"] != group.num_detectors or g["l_dz"].shape[0] != group.num_observables:
            raise ValueError(f"{group.label}: graph and shots disagree on detector/observable counts")
        end = group.shots if limit is None else min(limit, group.shots)
        starts = range(0, end, cfg.chunk_shots)   # boundaries fixed by chunk size, so --limit rounds up
        order = None                              # DEM <-> graph columns, for perturbed decodes
        for name in [*DECODES, *PERTURBED]:
            folder = chunk_dir(out, group, name)
            folder.mkdir(parents=True, exist_ok=True)
            pid = params_id(decode_params(name))
            errors = [0, 0]
            for index, start in enumerate(starts):
                stop = min(start + cfg.chunk_shots, group.shots)
                path = folder / f"chunk-{index:06d}.npz"
                if path.exists():
                    with np.load(path) as z:
                        same = (str(z["params_id"]) == pid and str(z["shots_fingerprint"]) == group.fingerprint
                                and (int(z["start"]), int(z["stop"])) == (start, stop))
                    if not same:
                        raise ValueError(f"{path} was written with different settings, shots or chunk "
                                         f"size; remove {folder} or use another --out")
                    continue
                if name in PERTURBED:
                    if order is None:
                        order = dem_order(group.decode_from[1], g)
                    arrays = decode_chunk_perturbed(gari, g, group, start, stop, name, threads, *order)
                    _write_atomic(path, arrays)
                    a = ensemble_arrays([arrays], 0, perturbation(decode_params(name))["size"])
                    errors[0] += int(a["s0_error"].sum())
                    print(f"{group.label} {name} [{start}:{stop}]: {arrays['member_seconds'].sum():.0f} s, "
                          f"mean iterations {a['s0_iterations'].mean():.1f}, errors so far this run "
                          f"{errors[0]}", flush=True)
                    continue
                arrays = decode_chunk(gari, g, group, start, stop, name, threads)
                _write_atomic(path, arrays)
                errors[0] += int((arrays["wrong"] | ~arrays["converged"]).sum())
                errors[1] += int(arrays["wrong"].sum())
                print(f"{group.label} {name} [{start}:{stop}]: {float(arrays['seconds']):.0f} s, "
                      f"mean iterations {arrays['iterations'].mean():.1f}, errors so far this run "
                      f"{errors[0]} ({errors[1]} native)", flush=True)


def _load_chunks(folder: Path, pid: str, fingerprint: str) -> dict[int, dict]:
    chunks = {}
    for f in sorted(folder.glob("chunk-*.npz")):
        with np.load(f) as z:
            if str(z["params_id"]) != pid:
                print(f"ignoring {f}: written with different settings")
                continue
            if str(z["shots_fingerprint"]) != fingerprint:
                raise ValueError(f"{f} decoded different shots from the current source -- the source "
                                 "changed after this run began; use another --out")
            chunks[int(z["start"])] = {k: z[k] for k in z.files}
    return chunks


def merge(groups: list[ShotGroup], out: Path) -> None:
    """Source setups plus GARI's, on the shots the included GARI decodes have covered.

    A decode is included when, in every circuit, it has covered every shot the
    furthest-along decode has.  One still running is named and left out, so it
    cannot shrink the others' coverage.
    """
    loaded = {}
    for group in groups:
        per_decode = {name: _load_chunks(chunk_dir(out, group, name),
                                         params_id(decode_params(name)), group.fingerprint)
                      for name in [*DECODES, *PERTURBED]}
        widest = max(per_decode.values(), key=len)
        if not widest:
            print(f"{group.label}: nothing decoded yet")
            continue
        loaded[group.key] = (per_decode, sorted(widest))
    names = [n for n in [*DECODES, *PERTURBED]
             if loaded and all(set(starts) <= set(per_decode[n]) for per_decode, starts in loaded.values())]
    for n in [*DECODES, *PERTURBED]:
        if n not in names:
            done = ", ".join(f"{len(per_decode[n])}/{len(starts)}" for per_decode, starts in loaded.values())
            print(f"{n}: {done} chunks decoded; left out until it covers every shot the others do")
    if not names:
        raise FileNotFoundError(f"no GARI results under {out / 'chunks'}; run first")
    setups = gari_setups(names)
    # As ReplayConfig.replay_id, over the setups merged.
    paired_id = hashlib.sha256(json.dumps([[s.name, s.setup_id] for s in setups]).encode()).hexdigest()[:12]

    merged, all_setups = {}, []
    for group in groups:
        if group.key not in loaded:
            continue
        per_decode, starts = loaded[group.key]
        some = per_decode[names[0]]
        idx = np.concatenate([np.arange(int(some[s]["start"]), int(some[s]["stop"])) for s in starts])
        if len(idx) < group.shots:
            print(f"{group.label}: {len(idx)} of {group.shots} shots decoded by every included decode; "
                  "results cover those shots only")

        # Source setups keep s0 .. s{S-1}, sliced to the decoded shots; GARI's follow.
        S = len(group.source_setups)
        arrays = {k: v[idx] for k, v in group.source_arrays.items()}
        seconds = list(group.source_seconds * len(idx) / group.shots)
        for j, setup in enumerate(setups, start=S):
            ps = [per_decode[setup.decoder][s] for s in starts]
            if setup.ensemble:
                arrays.update(ensemble_arrays(ps, j, setup.ensemble["size"]))
                seconds.append(float(sum(p["member_seconds"].sum() for p in ps)))
                continue
            wrong = np.concatenate([p["wrong"] for p in ps])
            converged = np.concatenate([p["converged"] for p in ps])
            arrays[f"s{j}_iterations"] = np.concatenate([p["iterations"] for p in ps])
            arrays[f"s{j}_converged"] = converged
            arrays[f"s{j}_valid"] = converged
            arrays[f"s{j}_error"] = wrong | ~converged
            seconds.append(sum(float(p["seconds"]) for p in ps))
        arrays["dets"], arrays["obs"] = group.dets[idx], group.obs[idx]

        all_setups = group.source_setups + setups
        merged[json.dumps(group.meta, sort_keys=True)] = {
            "names": [s.name for s in all_setups], "batches": len(starts),
            "seconds": np.array(seconds), "arrays": arrays, "circuit_sha": group.circuit_sha}

    stats = shot_taskstats(all_setups, paired_id, merged)
    write_stats_and_summary(out, all_setups, stats)
    write_per_shot(merged, out / "per_shot")
    written = ["summary.csv", "stats.csv", "per_shot/"]
    for file, make in (("paired.csv", paired_rows), ("sub_ensembles.csv", sub_ensemble_rows)):
        rows = [{**_ordered(meta), **row} for meta, row in make(all_setups, merged)]
        if rows:
            _write_rows(rows, out / file)
            written.append(file)
    shots = sum(len(m["arrays"]["dets"]) for m in merged.values())
    print(f"merged {shots} shot(s) over {len(merged)} circuit(s) -> {out}: {', '.join(written)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="a paired run directory that saved its shots")
    parser.add_argument("--out", help="output directory (default: results/gari/<source name>)")
    parser.add_argument("--limit", type=int, help="decode only the first N shots, rounded up to whole chunks")
    parser.add_argument("--chunk-shots", type=int, default=10000,
                        help="shots per chunk file and per call into the C decoder (default 10000)")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1,
                        help="OpenMP threads (default: all cores; ignored without OpenMP)")
    parser.add_argument("--gari-nms", default=os.environ.get("GARI_NMS", str(REPO.parent / "gari-nms")),
                        help="the gari-nms clone (default: $GARI_NMS, else next to this repo)")
    parser.add_argument("--lib", default=str(HERE / "build" / "libgari.so"),
                        help="the decoder built by `make -C baselines/gari`")
    parser.add_argument("--merge-only", action="store_true", help="merge what is on disk; decode nothing")
    args = parser.parse_args(argv)

    gari_nms = Path(args.gari_nms).resolve()
    if not (gari_nms / "helper_functions.py").is_file():
        raise FileNotFoundError(f"no gari-nms clone at {gari_nms}; pass --gari-nms or set GARI_NMS")
    sys.path.insert(0, str(gari_nms))
    source = Path(args.source)
    out = Path(args.out) if args.out else REPO / "results" / "gari" / source.resolve().name

    cfg = ReplayConfig(path=source / "config.toml", name=out.name, output_dir=out.parent, seed=0,
                       source=source, source_filters={}, external=[], chunk_shots=args.chunk_shots,
                       decoders={}, setups=gari_setups([*DECODES, *PERTURBED]))
    groups = load_groups(cfg)
    out.mkdir(parents=True, exist_ok=True)

    if not args.merge_only:
        if not Path(args.lib).is_file():
            raise FileNotFoundError(f"{args.lib} not found; build it with: make -C baselines/gari")
        gari = Gari(Path(args.lib))
        if not gari.openmp:
            print("decoder built without OpenMP: decoding on one thread", flush=True)
        commit = subprocess.run(["git", "-C", str(gari_nms), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        (out / "gari.json").write_text(json.dumps(
            {"source": str(source), "gari_nms": gari_nms.name, "gari_nms_commit": commit,
             "decodes": {n: decode_params(n) for n in [*DECODES, *PERTURBED]}}, indent=1) + "\n")
        run(cfg, groups, gari, out, args.limit, args.threads)
    merge(groups, out)


if __name__ == "__main__":
    main()
