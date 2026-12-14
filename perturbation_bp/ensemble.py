"""A single decoder or a perturbation ensemble, behind one ``decode`` call.

The perturbation ensemble ("best of N") runs ``N`` copies of a decoder, each on
priors perturbed by a fixed random direction, and keeps the *valid* member with
the fewest iterations.  Validity (the correction reproduces the syndrome), not
BP convergence, is the selection key so that OSD-repaired members count.

Both :class:`SingleDecoder` and :class:`PerturbationEnsemble` return a
:class:`Decoded`, so the sampler can treat every decoder setup identically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .decoders import make_decoder


@dataclass
class Decoded:
    correction: np.ndarray
    converged: bool
    valid: bool
    # The reported iteration count.  For an ensemble: the winner's, or -- when
    # no member is valid -- the minimum over members, which is then the
    # iteration ceiling, since a member only fails after exhausting its budget.
    iterations: int
    # Ensemble only: per-member iteration counts, validity and convergence, and
    # the winning member's index (-1 when no member is valid).
    member_iterations: np.ndarray | None = None
    member_valid: np.ndarray | None = None
    member_converged: np.ndarray | None = None
    winner: int = -1
    # Ensemble only, transient: every member's correction, so the caller -- who
    # knows the true observables -- can score each member's logical outcome.
    # Not stored anywhere.
    member_corrections: list[np.ndarray] | None = None


class SingleDecoder:
    def __init__(self, H, priors, spec: dict):
        self.decoder = make_decoder(H, priors, spec)

    def decode(self, syndrome: np.ndarray) -> Decoded:
        corr, conv, n_iter = self.decoder.decode(syndrome)
        valid = bool(np.array_equal(self.decoder.syndrome_of(corr), syndrome))
        return Decoded(correction=corr, converged=bool(conv), valid=valid, iterations=int(n_iter))


# The distribution each direction is drawn from, per mechanism.  ``None`` means
# this default; configs store a distribution only when it differs, so setups
# written before distributions existed keep their fingerprints.
DEFAULT_DIST = {"kind": "uniform", "low": -1.0, "high": 1.0}


def dist_label(dist: dict | None) -> str:
    """``uniform(-1 0)`` or ``normal(0 1)``: how a distribution reads in outputs.

    No comma, so summary.csv stays splittable by cut/awk.
    """
    dist = dist or DEFAULT_DIST
    if dist["kind"] == "normal":
        return "normal(0 1)"
    return f"uniform({dist['low']:g} {dist['high']:g})"


def perturbation_directions(num_mechanisms: int, size: int, seed: int,
                            dist: dict | None = None) -> list[np.ndarray]:
    """``size`` perturbation directions, each drawn per mechanism from ``dist``.

    ``dist`` is ``{"kind": "uniform", "low": a, "high": b}`` or
    ``{"kind": "normal"}`` (standard normal); the default is ``U(-1, 1)``.

    Seeded only by ``seed``, so ensembles that differ only in perturbation
    magnitude share directions -- the magnitude is then the only thing varying.
    The same holds across uniform ranges: numpy draws ``U(a, b)`` as
    ``a + (b - a) * U(0, 1)`` from one stream, so at a given seed every range is
    an exact affine map of the same draws.  The directions are drawn in order,
    so a smaller ensemble's directions are a prefix of a larger one's: its
    members are exactly the larger ensemble's first members, which is what lets
    smaller ensembles be reconstructed from recorded per-member results
    (``paired.sub_ensemble``).
    """
    dist = dist or DEFAULT_DIST
    rng = np.random.default_rng(seed)
    if dist["kind"] == "uniform":
        return [rng.uniform(dist["low"], dist["high"], size=num_mechanisms) for _ in range(size)]
    if dist["kind"] == "normal":
        return [rng.standard_normal(num_mechanisms) for _ in range(size)]
    raise ValueError(f"unknown perturbation distribution {dist['kind']!r}")


class PerturbationEnsemble:
    """``size`` decoders on priors ``clip(priors + perturb_size * u_j)``.

    The directions ``u_j`` are drawn once (see :func:`perturbation_directions`)
    and fixed for every shot.
    """

    def __init__(self, H, priors, spec: dict, size: int, perturb_size: float, seed: int,
                 dist: dict | None = None):
        self.members = [
            make_decoder(H, np.clip(priors + perturb_size * u, 1e-12, 1 - 1e-12), spec)
            for u in perturbation_directions(len(priors), size, seed, dist)
        ]

    def decode(self, syndrome: np.ndarray) -> Decoded:
        n = len(self.members)
        iters = np.empty(n, dtype=np.int64)
        valid = np.empty(n, dtype=bool)
        converged = np.empty(n, dtype=bool)
        corrections = []
        for j, dec in enumerate(self.members):
            corr, conv, n_iter = dec.decode(syndrome)
            corrections.append(corr)
            iters[j] = n_iter
            converged[j] = conv
            valid[j] = np.array_equal(dec.syndrome_of(corr), syndrome)

        if valid.any():
            # Fewest iterations among valid members; argmin breaks ties by index.
            winner = int(np.where(valid, iters, np.iinfo(np.int64).max).argmin())
            reported = int(iters[winner])
            correction = corrections[winner]
        else:
            winner = -1
            reported = int(iters.min())
            correction = corrections[0]

        return Decoded(
            correction=correction,
            converged=bool(converged.any()),
            valid=bool(valid.any()),
            iterations=reported,
            member_iterations=iters,
            member_valid=valid,
            member_converged=converged,
            winner=winner,
            member_corrections=corrections,
        )


def build_runner(H, priors, spec: dict, ensemble: dict | None):
    """A :class:`SingleDecoder`, or a :class:`PerturbationEnsemble` if ``ensemble`` is set.

    ``ensemble`` holds ``size``, ``perturb_size`` and ``seed``, plus ``dist``
    when the distribution is not the default.
    """
    if not ensemble:
        return SingleDecoder(H, priors, spec)
    return PerturbationEnsemble(
        H, priors, spec,
        size=ensemble["size"],
        perturb_size=ensemble["perturb_size"],
        seed=ensemble["seed"],
        dist=ensemble.get("dist"),
    )
