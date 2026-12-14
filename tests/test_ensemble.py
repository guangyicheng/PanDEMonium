import numpy as np
import pytest

from perturbation_bp.ensemble import PerturbationEnsemble, SingleDecoder, perturbation_directions

H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
SPEC = {"backend": "numpy", "method": "min_sum", "max_iter": 10}


class StubDecoder:
    """Returns a fixed (valid or invalid) correction after a fixed iteration count."""

    def __init__(self, iterations: int, valid: bool, tag: int):
        self.iterations, self.valid, self.tag = iterations, valid, tag

    def decode(self, syndrome):
        corr = np.array([self.tag, 0, 0], dtype=np.uint8)
        return corr, self.valid, self.iterations

    def syndrome_of(self, correction):
        return np.asarray([0, 0] if self.valid else [1, 1], dtype=np.uint8)


def ensemble_of(members):
    ens = PerturbationEnsemble(H, np.full(3, 0.01), SPEC, size=len(members), perturb_size=0.0, seed=0)
    ens.members = members
    return ens


def test_winner_is_fewest_iterations_among_valid_with_lowest_index_on_ties():
    ens = ensemble_of([StubDecoder(5, True, 0), StubDecoder(3, True, 1),
                       StubDecoder(3, True, 1), StubDecoder(1, False, 0)])
    d = ens.decode(np.zeros(2, dtype=np.uint8))
    assert d.winner == 1 and d.iterations == 3 and d.valid
    assert d.member_iterations.tolist() == [5, 3, 3, 1]
    assert d.member_valid.tolist() == [True, True, True, False]
    assert d.correction[0] == 1  # the winner's correction


def test_no_valid_member():
    ens = ensemble_of([StubDecoder(10, False, 0), StubDecoder(7, False, 0)])
    d = ens.decode(np.zeros(2, dtype=np.uint8))
    assert d.winner == -1 and not d.valid and d.iterations == 7


def test_directions_depend_only_on_seed():
    a = perturbation_directions(50, 4, seed=3)
    b = perturbation_directions(50, 8, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))  # a smaller ensemble is a prefix
    c = perturbation_directions(50, 4, seed=4)
    assert not np.array_equal(a[0], c[0])
    assert all(np.all(np.abs(x) <= 1) for x in a)


def test_default_directions_are_unchanged():
    # Runs collected before distributions existed must keep their members.
    rng = np.random.default_rng(3)
    want = [rng.uniform(-1.0, 1.0, size=50) for _ in range(4)]
    for dist in (None, {"kind": "uniform", "low": -1.0, "high": 1.0}):
        got = perturbation_directions(50, 4, seed=3, dist=dist)
        assert all(np.array_equal(x, y) for x, y in zip(got, want))


@pytest.mark.parametrize("dist", [{"kind": "uniform", "low": -1.0, "high": 0.0},
                                  {"kind": "uniform", "low": 0.0, "high": 1.0},
                                  {"kind": "normal"}])
def test_every_distribution_keeps_the_prefix_property(dist):
    a = perturbation_directions(2000, 4, seed=3, dist=dist)
    b = perturbation_directions(2000, 8, seed=3, dist=dist)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    u = np.concatenate(b)
    if dist["kind"] == "uniform":
        assert dist["low"] <= u.min() and u.max() <= dist["high"]
    else:  # standard normal
        assert abs(u.mean()) < 0.05 and abs(u.std() - 1) < 0.05 and u.min() < -2 and u.max() > 2


def test_uniform_ranges_share_draws_at_a_seed():
    base = perturbation_directions(50, 2, seed=3)
    up = perturbation_directions(50, 2, seed=3, dist={"kind": "uniform", "low": 0.0, "high": 1.0})
    assert all(np.allclose(y, (x + 1) / 2) for x, y in zip(base, up))


def test_one_sided_ranges_move_priors_one_way():
    priors = np.full(3, 0.01)
    down, up = (PerturbationEnsemble(H, priors, SPEC, size=4, perturb_size=1e-3, seed=0,
                                     dist={"kind": "uniform", "low": lo, "high": hi})
                for lo, hi in ((-1.0, 0.0), (0.0, 1.0)))
    assert all(np.all(m.priors <= priors) for m in down.members)
    assert all(np.all(m.priors >= priors) for m in up.members)


def test_perturbed_priors_are_clipped_into_range():
    priors = np.full(3, 1e-4)
    ens = PerturbationEnsemble(H, priors, SPEC, size=4, perturb_size=1e-2, seed=0)
    for m in ens.members:
        assert np.all((m.priors > 0) & (m.priors < 1))
        assert not np.allclose(m.priors, priors)


@pytest.mark.parametrize("runner_cls", ["single", "ensemble"])
def test_real_decoders_report_consistently(runner_cls):
    s = np.array([1, 0], dtype=np.uint8)
    runner = (SingleDecoder(H, np.full(3, 0.01), SPEC) if runner_cls == "single"
              else PerturbationEnsemble(H, np.full(3, 0.01), SPEC, size=3, perturb_size=1e-3, seed=1))
    d = runner.decode(s)
    assert d.valid and d.converged and d.correction.tolist() == [1, 0, 0]
    assert d.iterations >= 1
