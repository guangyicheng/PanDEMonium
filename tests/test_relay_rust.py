import numpy as np
import pytest

from perturbation_bp.decoders import check_spec, dem_to_matrices, make_decoder

from conftest import surface_circuit

pytest.importorskip("relay_bp", reason="the Rust relay_bp package is not installed")

REP_H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
RELAY_KW = dict(gamma0=0.15, pre_iter=30, set_max_iter=20, num_sets=20, stop_nconv=5)


@pytest.mark.parametrize("spec", [
    {"backend": "relay_rust"},
    {"backend": "relay_rust", "dtype": "f32"},
    {"backend": "relay_rust", "dtype": "i32", "data_scale_value": 8.0, "max_data_value": 65535.0},
    {"backend": "minsum_rust", "max_iter": 30},
    {"backend": "minsum_rust", "dtype": "f32", "max_iter": 30, "gamma0": 0.5},
    {"backend": "minsum_rust", "dtype": "i16", "max_iter": 30, "data_scale_value": 8.0},
    {"backend": "minsum_rust", "dtype": "fixed", "max_iter": 30, "int_bits": 8, "frac_bits": 8},
])
@pytest.mark.parametrize("syndrome, expected", [
    ([0, 0], [0, 0, 0]),
    ([1, 0], [1, 0, 0]),
    ([1, 1], [0, 1, 0]),
    ([0, 1], [0, 0, 1]),
])
def test_repetition_code(spec, syndrome, expected):
    dec = make_decoder(REP_H, np.full(3, 0.003), spec)
    corr, converged, n_iter = dec.decode(np.array(syndrome, dtype=np.uint8))
    assert converged and corr.tolist() == expected
    assert corr.dtype == np.uint8 and isinstance(n_iter, int) and n_iter >= 1


def test_sub_unit_scale_is_rejected_not_panicked():
    # data_scale_value < 1 truncates to 0 in an integer decoder; the Rust code
    # then divides by zero, which aborts the process instead of raising.
    with pytest.raises(ValueError, match="fixed-point scale"):
        make_decoder(REP_H, 0.003, {"backend": "relay_rust", "dtype": "i32", "data_scale_value": 0.05})
    # Floats are unaffected.
    make_decoder(REP_H, 0.003, {"backend": "relay_rust", "dtype": "f64", "data_scale_value": 0.05})


def test_unknown_dtype_and_typo_rejected():
    with pytest.raises(ValueError, match="unknown dtype"):
        make_decoder(REP_H, 0.003, {"backend": "relay_rust", "dtype": "f16"})
    with pytest.raises(ValueError, match="i8"):  # relay has no i8; min_sum does
        make_decoder(REP_H, 0.003, {"backend": "relay_rust", "dtype": "i8"})
    with pytest.raises(ValueError, match="max_iter"):  # relay takes pre_iter/set_max_iter
        check_spec({"backend": "relay_rust", "max_iter": 50})


def test_set_priors_rebuilds():
    dec = make_decoder(REP_H, 0.01, {"backend": "relay_rust", "gamma_dist_interval": [-0.24, 0.66]})
    before = dec._dec
    dec.set_priors(np.full(3, 0.02))
    assert dec._dec is not before
    assert np.allclose(dec.priors, 0.02)
    assert dec.decode(np.array([1, 0], dtype=np.uint8))[0].tolist() == [1, 0, 0]
    with pytest.raises(ValueError, match="strictly in"):
        dec.set_priors(np.full(3, 0.0))


def test_matches_python_clone_on_identical_gammas():
    """Same schedule and same gammas: the two implementations should mostly agree.

    They are not bit-identical -- float summation order differs, and min-sum
    messages often cancel to ~0 where the hard decision is a knife edge -- so
    this asserts close agreement, not equality.
    """
    circuit = surface_circuit(0.006)
    dem = circuit.detector_error_model(decompose_errors=False)
    H, priors, _ = dem_to_matrices(dem)
    gammas = np.random.default_rng(0).uniform(-0.24, 0.66, size=(8, H.shape[1]))
    kw = dict(gamma0=0.15, pre_iter=30, set_max_iter=20, num_sets=8, stop_nconv=1,
              explicit_gammas=gammas, alpha=None)
    rust = make_decoder(H, priors, {"backend": "relay_rust", **kw})
    py = make_decoder(H, priors, {"backend": "relay", "method": "min_sum", **kw})

    dets = circuit.compile_detector_sampler(seed=4).sample(120).astype(np.uint8)
    same_corr = same_conv = 0
    for s in dets:
        a = rust.decode(s)
        b = py.decode(s)
        same_corr += np.array_equal(a[0], b[0])
        same_conv += a[1] == b[1]
        assert not a[1] or np.array_equal(rust.syndrome_of(a[0]), s)  # converged => valid
    assert same_conv >= 0.95 * len(dets)
    assert same_corr >= 0.90 * len(dets)
