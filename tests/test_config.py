from pathlib import Path

import pytest

from perturbation_bp.config import load_config

from conftest import write_config

REPO = Path(__file__).resolve().parents[1]


def test_example_config_loads():
    cfg = load_config(REPO / "configs" / "example.toml")
    assert [s.name for s in cfg.setups] == ["relay", "relay_ens8_1e-3", "bposd", "minsum"]
    ens = cfg.setups[1].ensemble
    assert ens == {"size": 8, "perturb_size": 1e-3, "seed": 1}
    assert cfg.circuit_filters["code"] == "bicycle_bivariate_18_4_3"


def test_setup_id_tracks_parameters(tmp_path):
    a = load_config(write_config(tmp_path / "a.toml", tmp_path, tmp_path, ms_max_iter=30))
    b = load_config(write_config(tmp_path / "b.toml", tmp_path, tmp_path, ms_max_iter=31))
    ids = lambda cfg: {s.name: s.setup_id for s in cfg.setups}
    assert ids(a)["bposd"] == ids(b)["bposd"]
    assert ids(a)["ms"] != ids(b)["ms"] and ids(a)["ms_ens3"] != ids(b)["ms_ens3"]


ENS = "[[setups]]\nname = 'x'\ndecoder = 'ms'\nensemble_size = 3\nperturb_size = 1e-2\n"


def test_perturbation_distributions(tmp_path):
    def setup(lines):
        cfg = load_config(write_config(tmp_path / "d.toml", tmp_path, tmp_path, extra=ENS + lines))
        return next(s for s in cfg.setups if s.name == "x")

    default = setup("")
    assert "dist" not in default.ensemble  # so setup_id is what it was before distributions
    assert setup("perturb_dist = 'uniform'\nperturb_range = [-1, 1]").setup_id == default.setup_id
    down = setup("perturb_range = [-1, 0]")
    assert down.ensemble["dist"] == {"kind": "uniform", "low": -1.0, "high": 0.0}
    normal = setup("perturb_dist = 'normal'")
    assert normal.ensemble["dist"] == {"kind": "normal"}
    assert len({default.setup_id, down.setup_id, normal.setup_id}) == 3


@pytest.mark.parametrize("extra, match", [
    ("[bogus]\nx = 1", "unknown section"),
    ("[[setups]]\nname = 'x'\ndecoder = 'nope'", "not a \\[decoders"),
    ("[[setups]]\nname = 'ms'\ndecoder = 'ms'", "duplicate setup name"),
    ("[[setups]]\nname = 'x'\ndecoder = 'ms'\nperturb_size = 0.1", "go together"),
    ("[[setups]]\nname = 'x'\ndecoder = 'ms'\nseed = 3", "only applies to ensembles"),
    ("[[setups]]\nname = 'x y'\ndecoder = 'ms'", "name must match"),
    ("[decoders.bad]\nbackend = 'relay'\nnum_set = 3", "num_set"),
    ("[[setups]]\nname = 'x'\ndecoder = 'ms'\nperturb_dist = 'normal'", "only applies to ensembles"),
    (ENS + "perturb_dist = 'gauss'", "must be 'uniform' or 'normal'"),
    (ENS + "perturb_dist = 'normal'\nperturb_range = [-1, 1]", "takes no perturb_range"),
    (ENS + "perturb_range = [0, 0]", "low < high"),
    (ENS + "perturb_range = [-1, 0, 1]", "low < high"),
])
def test_config_errors(tmp_path, extra, match):
    path = write_config(tmp_path / "c.toml", tmp_path, tmp_path, extra=extra)
    with pytest.raises(ValueError, match=match):
        load_config(path)
