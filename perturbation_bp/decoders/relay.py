"""A pure-Python clone of the Relay-BP decoder (arXiv:2506.01779).

This mirrors the Rust implementation in ``crates/relay_bp`` closely enough to be
used as a reference/experimentation harness, while keeping the ``decode``
contract of :class:`~perturbation_bp.decoders.bp.BPDecoder`.

Relay-BP is ordinary min-sum BP plus three things:

* **Disordered memory strengths.**  The prior term used in the variable-node
  update is not the raw prior LLR but an exponentially-weighted blend of the
  prior and the *previous iteration's* posterior,
  ``lambda_eff_i = (1 - gamma_i) * lambda_i + gamma_i * posterior_i``.
  Giving every variable its own ``gamma_i`` breaks the trapping sets that stall
  uniform-memory BP.
* **Ensembling.**  The decoder is run as a sequence of "legs"; each leg redraws
  the ``gamma_i`` from ``Uniform(gamma_dist_interval)``.
* **Relaying.**  Between legs the *messages* are reset but the *posteriors* are
  not, so each leg starts from the previous leg's beliefs.

Every converged leg is scored by ``sum of lambda_i over the set bits`` (lower is
better -- the log-likelihood weight of the correction) and the best solution is
returned.

Correspondence with the Rust source
-----------------------------------
* leg loop, relaying, leg scoring   -> ``crates/relay_bp/src/bp/relay.rs``
* check/variable updates, memory    -> ``crates/relay_bp/src/bp/min_sum.rs``
* ``decoding_quality``              -> ``crates/relay_bp/src/decoder.rs``

Known, deliberate divergences from the Rust implementation are collected in
``DIVERGENCES`` at the bottom of this module.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .bp import BPDecoder


@dataclass
class RelayDecodeResult:
    """Detailed outcome of a single :meth:`RelayBPDecoder.decode_detailed` call."""

    correction: np.ndarray
    converged: bool
    n_iter: int  # summed over every leg that ran, as in the Rust version
    quality: float  # np.inf when no leg converged
    posterior: np.ndarray
    num_legs: int  # legs actually executed, including the pre leg
    num_converged_legs: int
    best_leg: int  # -1 when no leg converged; 0 is the pre leg
    leg_iterations: list[int] = field(default_factory=list)
    leg_converged: list[bool] = field(default_factory=list)


class RelayBPDecoder(BPDecoder):
    """Relay-BP over a binary parity-check matrix.

    :meth:`decode` returns ``(correction, converged, n_iter)`` where ``n_iter``
    is summed over every leg that ran.  OSD post-processing is inherited and
    fires only when no leg converged.

    Parameters
    ----------
    H:
        Parity-check matrix of shape ``(m, n)`` with 0/1 entries.
    error_priors:
        Prior error probability per bit, scalar or length-``n`` array.
    max_iter:
        Default per-leg iteration budget, used for both the pre leg and each
        relay leg.  ``pre_iter`` and ``set_max_iter`` override it individually.
    method:
        ``"min_sum"`` (as in the Rust implementation) or ``"sum_product"``.
    alpha:
        Min-sum normalization factor, with the Rust semantics: ``None`` means
        1.0, a positive value is a constant, and the sentinel ``0.0`` selects
        the ramp ``1 - 2 ** (-(iteration / alpha_iteration_scaling_factor))``,
        which restarts at every leg.
    alpha_iteration_scaling_factor:
        Time constant of the ``alpha`` ramp; ignored unless ``alpha == 0.0``.
    gamma0:
        Uniform memory strength for the pre leg.  ``None`` disables memory there
        (plain min-sum); relay legs always use disordered memory.
    pre_iter:
        Iteration budget for the pre leg.  Defaults to ``max_iter``.
    num_sets:
        Number of relay legs to run after the pre leg.
    set_max_iter:
        Iteration budget per relay leg.  Defaults to ``max_iter``.
    gamma_dist_interval:
        ``(low, high)`` of the uniform distribution the per-variable memory
        strengths are drawn from at each relay leg.
    explicit_gammas:
        Optional ``(num_gamma_sets, n)`` array of memory strengths used instead
        of sampling.  Leg ``k`` uses row ``k % num_gamma_sets`` (so row 0 is
        only reached by wrapping -- reproduced deliberately to match Rust).
    stop_nconv:
        Stop once this many legs have converged; the best of them is returned.
    stopping_criterion:
        ``"nconv"`` (default), ``"pre_iter"`` (stop iff the pre leg converges),
        or ``"all"`` (always run every leg and keep the best).
    seed:
        Seed for the memory-strength RNG.  The generator advances across
        ``decode`` calls, so a batch is reproducible as a sequence.
    osd_order, osd_cs_count:
        Passed through to the inherited OSD post-processing.
    """

    def __init__(
        self,
        H,
        error_priors=0.01,
        max_iter: int = 60,
        method: str = "min_sum",
        alpha: float | None = None,
        alpha_iteration_scaling_factor: float = 1.0,
        gamma0: float | None = 0.1,
        pre_iter: int | None = None,
        num_sets: int = 60,
        set_max_iter: int | None = None,
        gamma_dist_interval: tuple[float, float] = (-0.24, 0.66),
        explicit_gammas=None,
        stop_nconv: int = 1,
        stopping_criterion: str = "nconv",
        seed: int = 0,
        osd_order: int = -1,
        osd_cs_count: int = 15,
    ):
        # The parent coerces alpha with float(), which would reject None, and it
        # is re-set per iteration anyway -- see _alpha_for_iteration.
        super().__init__(
            H,
            error_priors=error_priors,
            max_iter=max_iter,
            method=method,
            alpha=1.0,
            osd_order=osd_order,
            osd_cs_count=osd_cs_count,
        )

        self.alpha_config = None if alpha is None else float(alpha)
        self.alpha_iteration_scaling_factor = float(alpha_iteration_scaling_factor)
        if self.alpha_config == 0.0 and self.alpha_iteration_scaling_factor == 0.0:
            raise ValueError(
                "alpha=0.0 selects the iteration ramp, which needs a non-zero "
                "alpha_iteration_scaling_factor"
            )

        self.pre_iter = int(max_iter if pre_iter is None else pre_iter)
        self.set_max_iter = int(max_iter if set_max_iter is None else set_max_iter)
        self.num_sets = int(num_sets)
        self.gamma0 = None if gamma0 is None else float(gamma0)
        self.gamma_dist_interval = (
            float(gamma_dist_interval[0]),
            float(gamma_dist_interval[1]),
        )
        if self.gamma_dist_interval[0] >= self.gamma_dist_interval[1]:
            raise ValueError("gamma_dist_interval must be (low, high) with low < high")

        if stopping_criterion not in ("nconv", "pre_iter", "all"):
            raise ValueError(
                "stopping_criterion must be 'nconv', 'pre_iter' or 'all', "
                f"got {stopping_criterion!r}"
            )
        self.stopping_criterion = stopping_criterion
        self.stop_nconv = int(stop_nconv)

        if explicit_gammas is None:
            self.explicit_gammas = None
        else:
            g = np.asarray(explicit_gammas, dtype=float)
            if g.ndim != 2:
                raise ValueError("explicit_gammas must be 2D, (num_gamma_sets, n)")
            if g.shape[1] != self.n:
                raise ValueError(
                    f"explicit_gammas has {g.shape[1]} columns but there are "
                    f"{self.n} variable nodes"
                )
            if self.num_sets > g.shape[0]:
                warnings.warn(
                    f"explicit_gammas supplies {g.shape[0]} gamma sets for "
                    f"{self.num_sets} relay legs; legs will be reused",
                    stacklevel=2,
                )
            self.explicit_gammas = g

        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def reset_rng(self, seed: int | None = None) -> None:
        """Rewind the memory-strength generator (to ``seed``, or the original)."""
        self._rng = np.random.default_rng(self.seed if seed is None else int(seed))

    # ------------------------------------------------------------------ #
    # Relay machinery
    # ------------------------------------------------------------------ #
    def _alpha_for_iteration(self, iteration: int) -> float:
        """Min-sum scaling factor for a 0-based within-leg iteration index."""
        a = self.alpha_config
        if a is None:
            a = 1.0
        elif a == 0.0:
            a = 1.0 - 2.0 ** (-((iteration + 1) / self.alpha_iteration_scaling_factor))
        if a < 0.0:
            a = 1.0
        return a

    def _gammas_for_leg(self, leg: int) -> np.ndarray:
        """Memory strengths for a leg.  Leg 0 is the pre leg, legs >= 1 relay."""
        if leg == 0:
            return np.full(self.n, 0.0 if self.gamma0 is None else self.gamma0)
        if self.explicit_gammas is not None:
            return self.explicit_gammas[leg % self.explicit_gammas.shape[0]]
        low, high = self.gamma_dist_interval
        return self._rng.uniform(low, high, size=self.n)

    def decoding_quality(self, correction) -> float:
        """Log-likelihood weight of a correction; lower is better.

        Sum of the prior LLRs over the set bits, skipping non-finite entries --
        the metric the Rust ``Decoder::get_decoding_quality`` uses to rank
        converged legs.  Reads the *physical* priors, deliberately decoupled
        from anything that tweaks the message-passing priors.
        """
        bits = np.asarray(correction, dtype=bool)
        llr = self.prior_llr
        return float(np.sum(llr[bits & np.isfinite(llr)]))

    def _run_leg(self, s, chk_sign, gamma, posterior, max_iter):
        """Run one BP leg.

        Messages always start fresh (var->chk at the raw prior LLR, chk->var at
        zero); ``posterior`` is passed in and carried out, which is the relaying.
        """
        chk, bit = self.chk_idx, self.bit_idx
        lam = self.prior_llr

        msg_v2c = lam[bit].copy()
        correction = np.zeros(self.n, dtype=np.uint8)
        converged = False
        n_iter = 0

        for iteration in range(max_iter):
            # The inherited check-node updates read self.alpha.
            self.alpha = self._alpha_for_iteration(iteration)

            if self.method == "sum_product":
                msg_c2v = self._check_update_sum_product(msg_v2c, chk, chk_sign)
            else:
                msg_c2v = self._check_update_min_sum(msg_v2c, chk, chk_sign)

            # Memory blend: EWA of the prior and the previous posterior.
            eff_prior = (1.0 - gamma) * lam + gamma * posterior
            posterior = eff_prior + np.bincount(bit, weights=msg_c2v, minlength=self.n)
            correction = (posterior <= 0.0).astype(np.uint8)

            msg_v2c = posterior[bit] - msg_c2v

            n_iter = iteration + 1
            if np.array_equal(self.syndrome_of(correction), s):
                converged = True
                break

        return correction, converged, n_iter, posterior

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def decode(self, syndrome):
        """Decode a single syndrome: ``(correction, converged, n_iter)``.

        ``converged`` is ``True`` if at least one leg explained the syndrome;
        ``n_iter`` is summed over every leg that ran.
        """
        result = self.decode_detailed(syndrome)
        return result.correction, result.converged, result.n_iter

    def decode_detailed(self, syndrome) -> RelayDecodeResult:
        """Decode a single syndrome, returning per-leg detail.

        Runs the pre leg, early-exits if the stopping criterion is already met,
        then relays through up to ``num_sets`` legs keeping the strictly-best
        converged solution.  If nothing converges the pre leg's output is
        returned, as in the Rust code.
        """
        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        if s.size != self.m:
            raise ValueError(f"syndrome must have length {self.m}, got {s.size}")

        chk_sign = np.where(s == 1, -1.0, 1.0)
        # Posteriors seed at the prior when memory is on, else at zero; with
        # gamma == 0 the blend collapses to the raw prior either way.
        posterior = self.prior_llr.copy() if self.gamma0 is not None else np.zeros(self.n)

        total_iterations = 0
        num_conv = 0
        best_quality = np.inf
        best_leg = -1
        leg_iterations: list[int] = []
        leg_converged: list[bool] = []
        result_correction = None
        result_posterior = None

        for leg in range(self.num_sets + 1):
            max_iter = self.pre_iter if leg == 0 else self.set_max_iter
            gamma = self._gammas_for_leg(leg)

            # Messages are reset here; `posterior` is not -- that is the relay.
            correction, converged, n_iter, posterior = self._run_leg(
                s, chk_sign, gamma, posterior, max_iter
            )
            total_iterations += n_iter
            leg_iterations.append(n_iter)
            leg_converged.append(converged)

            if leg == 0:
                result_correction = correction
                result_posterior = posterior

            if converged:
                num_conv += 1
                quality = self.decoding_quality(correction)
                if quality < best_quality:  # strict: ties keep the earlier leg
                    best_quality = quality
                    best_leg = leg
                    result_correction = correction
                    result_posterior = posterior

                if self.stopping_criterion == "nconv" and num_conv >= self.stop_nconv:
                    break
                if leg == 0 and self.stopping_criterion == "pre_iter":
                    break

        converged = num_conv > 0
        correction = result_correction
        if not converged and self.osd_order >= 0:
            correction = self._osd(s, result_posterior)

        return RelayDecodeResult(
            correction=correction,
            converged=converged,
            n_iter=total_iterations,
            quality=best_quality,
            posterior=result_posterior,
            num_legs=len(leg_iterations),
            num_converged_legs=num_conv,
            best_leg=best_leg,
            leg_iterations=leg_iterations,
            leg_converged=leg_converged,
        )


# ---------------------------------------------------------------------- #
# Deliberate divergences from crates/relay_bp
# ---------------------------------------------------------------------- #
DIVERGENCES = """
1. Degree-1 checks.  When a check has a single incident edge the "minimum
   excluding self" is over an empty set.  Rust emits a saturating max_value;
   this module emits 0.0 (no information), which is numerically safer.  Only
   matters if H has degree-1 rows, which is uncommon in a circuit-level DEM.

2. RNG.  Rust uses rand's StdRng, this uses numpy's PCG64, so sampled gammas
   differ even for the same seed.  Pass `explicit_gammas` to both to compare
   runs bit-for-bit.

3. Fixed-point emulation is not ported; this module is float64 only.

4. Parallelism, progress bars and the relay logging file are not ported.

5. OSD post-processing is inherited from BPDecoder and has no Rust counterpart.
   It runs only when no leg converged, so it never affects a converged result.

6. Floating-point summation order.  Rust accumulates posteriors with sequential
   sweeps; this module uses a bincount segment sum plus `posterior - c2v`.  They
   differ in the last ulp, and since min-sum messages often cancel to ~0 the
   `posterior <= 0` hard decision can flip -- a small fraction of shots (~0.5%
   in the original self-test) decode differently despite identical dynamics.
"""
