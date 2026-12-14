"""Decoder backends and a factory that builds them from config dicts.

Every backend takes ``(H, error_priors=..., **params)`` and exposes

* ``decode(syndrome) -> (correction, converged, n_iter)``
* ``syndrome_of(correction)`` -- ``H @ correction mod 2``
* ``set_priors(error_priors)``

A decoder spec is a dict with a ``backend`` key plus that backend's constructor
parameters, e.g. ``{"backend": "relay", "max_iter": 60, "num_sets": 300}``.
Backends are imported lazily so a missing optional dependency (``ldpc``) only
matters if that backend is actually used.
"""

from __future__ import annotations

import importlib
import inspect
import sys

from .bp import BPDecoder, dem_to_matrices

__all__ = ["BACKENDS", "BPDecoder", "dem_to_matrices", "decoder_class", "check_spec", "is_seeded",
           "make_decoder"]

BACKENDS = {
    "numpy": ("perturbation_bp.decoders.bp", "BPDecoder"),
    "ldpc": ("perturbation_bp.decoders.ldpc_backend", "LdpcBPDecoder"),
    "relay": ("perturbation_bp.decoders.relay", "RelayBPDecoder"),
    "relay_rust": ("perturbation_bp.decoders.relay_rust", "RelayBPRustDecoder"),
    "minsum_rust": ("perturbation_bp.decoders.relay_rust", "MinSumBPRustDecoder"),
}

# Third-party package each backend needs, for the error message when it is absent.
_PIP_PACKAGES = {"ldpc": "ldpc", "relay_rust": "relay-bp", "minsum_rust": "relay-bp"}

# Supplied by the caller, never by a spec.
_RESERVED = {"self", "H", "error_priors"}


def decoder_class(backend: str):
    """The class implementing ``backend``.

    A backend whose package is missing raises here -- at config-load time -- and
    is never silently replaced by another backend.
    """
    try:
        module, name = BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}; use one of {sorted(BACKENDS)}") from None
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as e:
        package = _PIP_PACKAGES.get(backend, backend)
        raise ValueError(
            f"backend {backend!r} needs the {package!r} package, which is not installed "
            f"for {sys.executable} ({e}).  Install it (pip install {package}) or choose a "
            f"different backend -- nothing is substituted automatically."
        ) from None


def check_spec(spec: dict) -> None:
    """Raise ``ValueError`` if ``spec`` names an unknown backend or parameter.

    Catching a typo here turns it into an error at config-load time rather than
    a silently ignored setting in a multi-hour run.
    """
    if "backend" not in spec:
        raise ValueError("decoder spec is missing 'backend'")
    params = {k: v for k, v in spec.items() if k != "backend"}
    allowed = set(inspect.signature(decoder_class(spec["backend"]).__init__).parameters) - _RESERVED
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(
            f"unknown parameter(s) {sorted(unknown)} for backend {spec['backend']!r}; "
            f"allowed: {sorted(allowed)}"
        )


def is_seeded(spec: dict) -> bool:
    """True if the backend draws random numbers, i.e. its constructor takes a ``seed``."""
    return "seed" in inspect.signature(decoder_class(spec["backend"]).__init__).parameters


def make_decoder(H, priors, spec: dict):
    """Build the decoder described by ``spec`` for parity-check matrix ``H``."""
    params = {k: v for k, v in spec.items() if k != "backend"}
    return decoder_class(spec["backend"])(H, error_priors=priors, **params)
