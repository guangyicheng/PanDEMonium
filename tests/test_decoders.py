import numpy as np
import pytest
import stim
from scipy.sparse import csr_matrix

from perturbation_bp.decoders import BACKENDS, BPDecoder, check_spec, dem_to_matrices, make_decoder
from perturbation_bp.decoders.relay import RelayBPDecoder

from conftest import spec_for, surface_circuit

REP_H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)


@pytest.mark.parametrize("backend", sorted(BACKENDS))
@pytest.mark.parametrize("syndrome, expected", [
    ([0, 0], [0, 0, 0]),
    ([1, 0], [1, 0, 0]),
    ([1, 1], [0, 1, 0]),
    ([0, 1], [0, 0, 1]),
])
def test_repetition_code(backend, syndrome, expected):
    dec = make_decoder(REP_H, np.full(3, 0.003), spec_for(backend))
    corr, converged, n_iter = dec.decode(np.array(syndrome, dtype=np.uint8))
    assert converged
    assert corr.tolist() == expected
    assert corr.dtype == np.uint8 and isinstance(n_iter, int)


@pytest.mark.parametrize("backend", sorted(BACKENDS))
def test_zero_syndrome_is_one_iteration(backend):
    # Right after a long decode, so a count left over from it would show.  ldpc
    # skips BP on a zero syndrome without resetting its iteration counter.
    rng = np.random.default_rng(0)
    H = (rng.random((20, 50)) < 0.12).astype(np.uint8)
    dec = make_decoder(H, 0.05, spec_for(backend))
    dec.decode(np.ones(20, dtype=np.uint8))
    corr, converged, n_iter = dec.decode(np.zeros(20, dtype=np.uint8))
    assert converged and not corr.any()
    assert n_iter == 1


@pytest.mark.parametrize("backend", sorted(BACKENDS))
def test_dense_and_sparse_H_agree(backend):
    rng = np.random.default_rng(0)
    H = (rng.random((20, 50)) < 0.12).astype(np.uint8)
    s = (H @ (rng.random(50) < 0.05).astype(np.uint8) % 2).astype(np.uint8)
    spec = spec_for(backend)
    a = make_decoder(H, 0.05, spec).decode(s)
    b = make_decoder(csr_matrix(H), 0.05, spec).decode(s)
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]


def _reference_min_sum(dec, msg_v2c, chk, chk_sign):
    """The original per-edge loop implementation, kept as a test oracle."""
    sign = np.sign(msg_v2c)
    sign[sign == 0] = 1.0
    mag = np.abs(msg_v2c)
    prod_sign = np.ones(dec.m)
    np.multiply.at(prod_sign, chk, sign)
    ext_sign = prod_sign[chk] * sign
    min1 = np.full(dec.m, np.inf)
    min2 = np.full(dec.m, np.inf)
    for e in range(dec.n_edges):
        c, v = chk[e], mag[e]
        if v < min1[c]:
            min2[c], min1[c] = min1[c], v
        elif v < min2[c]:
            min2[c] = v
    ext_mag = np.where(mag == min1[chk], min2[chk], min1[chk])
    ext_mag[~np.isfinite(ext_mag)] = 0.0
    return chk_sign[chk] * dec.alpha * ext_sign * ext_mag


def _reference_sum_product(dec, msg_v2c, chk, chk_sign):
    """The original np.*.at implementation, kept as a test oracle."""
    t = np.tanh(np.clip(msg_v2c / 2.0, -30, 30))
    sign = np.sign(t)
    sign[sign == 0] = 1.0
    logmag = np.log(np.abs(t) + 1e-12)
    prod_sign = np.ones(dec.m)
    np.multiply.at(prod_sign, chk, sign)
    sum_logmag = np.zeros(dec.m)
    np.add.at(sum_logmag, chk, logmag)
    ext_prod = np.clip(prod_sign[chk] * sign * np.exp(sum_logmag[chk] - logmag), -1 + 1e-12, 1 - 1e-12)
    return chk_sign[chk] * 2.0 * np.arctanh(ext_prod)


def test_vectorized_check_updates_match_reference():
    rng = np.random.default_rng(1234)
    H = (rng.random((40, 90)) < 0.09).astype(np.uint8)
    H[H.sum(axis=1) == 0, 0] = 1
    H[3] = 0  # an empty check must not break the segment bookkeeping
    dec = BPDecoder(H, error_priors=0.02)
    dec.alpha = 0.875
    for _ in range(20):
        msg = rng.normal(0.0, 3.0, size=dec.n_edges)
        msg[rng.random(msg.size) < 0.25] = 1.5  # ties exercise min-with-multiplicity
        chk_sign = np.where(rng.random(dec.m) < 0.5, -1.0, 1.0)
        args = (msg, dec.chk_idx, chk_sign)
        assert np.array_equal(dec._check_update_min_sum(*args), _reference_min_sum(dec, *args))
        np.testing.assert_allclose(dec._check_update_sum_product(*args),
                                   _reference_sum_product(dec, *args), rtol=1e-12, atol=1e-12)


def test_relaying_rescues_starved_pre_leg():
    # Two iterations per leg is far too few for the pre leg alone, so any success
    # here comes from posteriors carried across legs.
    rng = np.random.default_rng(1234)
    H = (rng.random((40, 90)) < 0.09).astype(np.uint8)
    H[H.sum(axis=1) == 0, 0] = 1
    dec = RelayBPDecoder(H, error_priors=0.02, max_iter=2, num_sets=30, stop_nconv=3)
    probe = np.random.default_rng(99)
    rescued = 0
    for _ in range(60):
        err = (probe.random(90) < 0.04).astype(np.uint8)
        res = dec.decode_detailed(dec.syndrome_of(err))
        rescued += int(res.converged and not res.leg_converged[0])
    assert rescued > 0


@pytest.mark.parametrize("backend", ["numpy", "ldpc"])
@pytest.mark.parametrize("osd_order", [0, 2])
def test_osd_always_valid(backend, osd_order):
    dem = surface_circuit(0.01).detector_error_model(decompose_errors=False)
    H, priors, _ = dem_to_matrices(dem)
    dec = make_decoder(H, priors, {"backend": backend, "method": "min_sum", "max_iter": 2,
                                   "osd_order": osd_order, "osd_cs_count": 5})
    dets = surface_circuit(0.01).compile_detector_sampler(seed=3).sample(40).astype(np.uint8)
    for s in dets:
        corr, _, _ = dec.decode(s)
        assert np.array_equal(dec.syndrome_of(corr), s)


def test_dem_to_matrices_xors_decomposed_components():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 D1 ^ D1 D2 L0
        error(0.2) D2
        detector D3
    """)
    H, priors, obs = dem_to_matrices(dem)
    assert H.shape == (4, 2) and obs.shape == (1, 2)
    assert H.toarray().tolist() == [[1, 0], [0, 0], [1, 1], [0, 0]]
    assert obs.toarray().tolist() == [[1, 0]]
    assert priors.tolist() == [0.1, 0.2]


def test_check_spec_rejects_typos():
    check_spec({"backend": "relay", "num_sets": 10, "gamma0": 0.1})
    with pytest.raises(ValueError, match="num_set"):
        check_spec({"backend": "relay", "num_set": 10})
    with pytest.raises(ValueError, match="unknown backend"):
        check_spec({"backend": "rust"})
    with pytest.raises(ValueError, match="missing 'backend'"):
        check_spec({"max_iter": 3})
