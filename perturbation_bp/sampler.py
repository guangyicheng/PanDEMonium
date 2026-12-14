"""A ``sinter.Sampler`` that benchmarks one decoder setup on one circuit.

Each sinter task is one (circuit, setup) pair; sinter owns worker processes,
batching, the ``max_shots`` / ``max_errors`` stopping rule and save/resume.
The sampler draws its own shots (rather than being a ``sinter.Decoder``) so it
can report iteration statistics, which sinter accumulates through
``custom_counts``.  Because sinter only keeps running totals, those give means
and rates, not per-shot distributions.

A shot counts as a logical error when the correction does not reproduce the
syndrome, or reproduces it but flips the wrong logical observables.

``custom_counts`` keys (all integer totals over shots):

* ``iterations``          -- reported iterations (the winner's, for an ensemble)
* ``converged``           -- shots where BP converged (any member, for an ensemble)
* ``valid``               -- shots with a syndrome-valid correction
* ``member_iterations``   -- ensemble only: iterations summed over all members
* ``member_iterations_max`` -- ensemble only: the slowest member's iterations
"""

from __future__ import annotations

import os
from collections import Counter
from time import perf_counter

import numpy as np
import sinter
import stim

from .decoders import dem_to_matrices
from .ensemble import build_runner


def undecomposed_dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    # BP decodes hyperedges directly, so it never needs a graphlike DEM (and BB
    # circuits cannot be decomposed at all).  Built here rather than taken from
    # the task, because sinter's default DEM is decomposed where possible.
    return circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)


class SetupSampler(sinter.Sampler):
    """Samples shots from a task's circuit and decodes them with one setup.

    Holds only plain data (decoder spec and ensemble parameters), so it pickles
    cheaply to sinter's worker processes; decoders are built per worker in
    :meth:`compiled_sampler_for_task`.
    """

    def __init__(self, spec: dict, ensemble: dict | None):
        self.spec = spec
        self.ensemble = ensemble

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        dem = undecomposed_dem(task.circuit)
        H, priors, obs_matrix = dem_to_matrices(dem)
        runner = build_runner(H, priors, self.spec, self.ensemble)
        return _CompiledSetupSampler(task.circuit, obs_matrix, runner, is_ensemble=bool(self.ensemble))


class _CompiledSetupSampler(sinter.CompiledSampler):
    def __init__(self, circuit: stim.Circuit, obs_matrix, runner, is_ensemble: bool):
        # Seeded from os.urandom: sinter may run the same task in several worker
        # processes (and Slurm may run it in several jobs); their shots must be
        # independent, not duplicates.
        seed = int.from_bytes(os.urandom(8), "little") >> 1
        self._stim_sampler = circuit.compile_detector_sampler(seed=seed)
        self._obs_matrix = obs_matrix
        self._runner = runner
        self._is_ensemble = is_ensemble

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        t0 = perf_counter()
        dets, obs_flips = self._stim_sampler.sample(suggested_shots, separate_observables=True)
        dets = dets.astype(np.uint8)

        errors = 0
        counts = Counter()
        for k in range(dets.shape[0]):
            d = self._runner.decode(dets[k])
            predicted = ((self._obs_matrix @ d.correction.astype(np.int64)) & 1).astype(bool)
            errors += int(not d.valid or not np.array_equal(predicted, obs_flips[k]))
            counts["iterations"] += d.iterations
            counts["converged"] += int(d.converged)
            counts["valid"] += int(d.valid)
            if self._is_ensemble:
                counts["member_iterations"] += int(d.member_iterations.sum())
                counts["member_iterations_max"] += int(d.member_iterations.max())

        return sinter.AnonTaskStats(
            shots=dets.shape[0],
            errors=errors,
            seconds=perf_counter() - t0,
            custom_counts=counts,
        )
