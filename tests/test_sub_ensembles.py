"""Reconstructing smaller ensembles from a larger one's per-member records."""

import csv
import importlib.util
import re

import numpy as np
import pytest

from perturbation_bp.config import load_config
from perturbation_bp.paired import sub_ensemble
from perturbation_bp.run import merge, run

DECODERS = {
    "numpy": '[decoders.d]\nbackend = "numpy"\nmethod = "min_sum"\nalpha = 0.9\nmax_iter = 30',
    "relay_rust": '[decoders.d]\nbackend = "relay_rust"\npre_iter = 20\nset_max_iter = 20\n'
                  'num_sets = 10\nstop_nconv = 1',
}
SIZES = {"ens4": 4, "ens2": 2, "ens1": 1}


def write_ensemble_config(tmp_path, circuit_dir, decoder_block):
    """Paired run of one decoder, alone and as 4-, 2- and 1-member ensembles.

    Same seed and perturbation size throughout, so ens2 and ens1 are -- if the
    prefix property holds -- exactly the first members of ens4.
    """
    setups = "\n".join(
        f'[[setups]]\nname = "{name}"\ndecoder = "d"\nensemble_size = {size}\nperturb_size = 1e-2'
        for name, size in SIZES.items())
    path = tmp_path / "c.toml"
    path.write_text(f"""
[experiment]
name = "sub"
output_dir = "{tmp_path / 'results'}"
seed = 7

[circuits]
paths = ["{circuit_dir}"]

[collection]
max_shots = 150
mode = "paired"
batch_seconds = 0.05

{decoder_block}

[[setups]]
name = "plain"
decoder = "d"

{setups}
""")
    return load_config(path)


def test_selection_rule_by_hand():
    a = {
        "s0_member_iterations": np.array([[5, 3, 3, 7], [10, 7, 9, 8], [4, 9, 2, 6]]),
        "s0_member_valid": np.array([[1, 1, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=bool),
        "s0_member_error": np.array([[0, 1, 0, 1], [1, 1, 1, 1], [1, 0, 1, 0]], dtype=bool),
        "s0_member_converged": np.array([[1, 1, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=bool),
    }
    full = sub_ensemble(a, 0, 4)
    assert full["winner"].tolist() == [1, -1, 2]          # tie 3 vs 3 goes to the lower index
    assert full["iterations"].tolist() == [3, 7, 2]       # no valid member: the minimum
    assert full["error"].tolist() == [True, True, True]
    two = sub_ensemble(a, 0, 2)
    assert two["winner"].tolist() == [1, -1, 1]
    assert two["iterations"].tolist() == [3, 7, 9]
    assert two["error"].tolist() == [True, True, False]   # shot 2's winner changes with k
    assert two["work"].tolist() == [8, 17, 13]
    one = sub_ensemble(a, 0, 1)
    assert one["winner"].tolist() == [0, -1, -1]
    assert one["iterations"].tolist() == [5, 10, 4]
    assert one["error"].tolist() == [False, True, True]
    assert one["valid"].tolist() == [True, False, False]
    assert one["converged"].tolist() == [True, False, False]


@pytest.mark.parametrize("backend", ["numpy", "relay_rust"])
def test_reconstruction_matches_real_smaller_ensembles(tmp_path, circuit_dir, backend):
    if backend == "relay_rust" and importlib.util.find_spec("relay_bp") is None:
        pytest.skip("relay_bp not installed")
    cfg = write_ensemble_config(tmp_path, circuit_dir, DECODERS[backend])
    run(cfg, workers=2)
    merge(cfg)
    index = {s.name: i for i, s in enumerate(cfg.setups)}
    big = index["ens4"]

    winners_beyond_two = errors = 0
    for f in (cfg.run_dir / "per_shot").glob("*.npz"):
        z = dict(np.load(f))
        # Smaller ensembles, rebuilt from ens4's records, must equal the real
        # runs on every shot.
        for name, k in SIZES.items():
            rebuilt, real = sub_ensemble(z, big, k), index[name]
            assert np.array_equal(rebuilt["iterations"], z[f"s{real}_iterations"]), name
            assert np.array_equal(rebuilt["error"], z[f"s{real}_error"]), name
            assert np.array_equal(rebuilt["valid"], z[f"s{real}_valid"]), name
            assert np.array_equal(rebuilt["converged"], z[f"s{real}_converged"]), name
            assert np.array_equal(rebuilt["winner"], z[f"s{real}_winner"]), name
            assert np.array_equal(rebuilt["work"], z[f"s{real}_member_iterations"].sum(axis=1)), name
        winners_beyond_two += int((z[f"s{big}_winner"] >= 2).sum())
        errors += int(z[f"s{big}_error"].sum())
    # Guard against a vacuous pass: the reconstruction must have had real work to do.
    assert winners_beyond_two > 0, "members 2-3 never won, so sizes 2 and 4 never differed"
    assert errors > 0, "no errors, so error reconstruction went untested"

    # sub_ensembles.csv carries the same numbers as the real runs' summary rows.
    with open(cfg.run_dir / "summary.csv") as fh:
        summary = {(r["error_rate"], r["setup"]): r for r in csv.DictReader(fh)}
    with open(cfg.run_dir / "sub_ensembles.csv") as fh:
        rebuilt_rows = [r for r in csv.DictReader(fh) if r["setup"] == "ens4"]
    assert len(rebuilt_rows) == 2 * 4  # circuits x sizes 1-4
    for r in rebuilt_rows:
        real = next((n for n, k in SIZES.items() if k == int(r["members"])), None)
        if real is None:
            continue  # size 3 has no real run to compare with
        s = summary[(r["error_rate"], real)]
        assert r["shots"] == s["shots"] and r["errors"] == s["errors"]
        for col in ("mean_iterations", "mean_member_iterations", "converged_rate", "valid_rate"):
            assert float(r[col]) == pytest.approx(float(s[col])), (real, col)


def test_merge_drops_arrays_missing_from_some_files(tmp_path, circuit_dir, capsys):
    """Files without per-member errors (e.g. written before they were recorded)
    must not be concatenated with files that have them: the array would
    misalign against the shots."""
    cfg = write_ensemble_config(tmp_path, circuit_dir, DECODERS["numpy"])
    run(cfg, workers=2)
    f = sorted((cfg.run_dir / "shots").glob("*/batch-*.npz"))[0]
    z = dict(np.load(f))
    del z["s1_member_error"]
    with open(f, "wb") as fh:
        np.savez(fh, **z)

    merge(cfg)
    assert "missing from some batch files" in capsys.readouterr().out
    damaged = f.parent.name
    for g in (cfg.run_dir / "per_shot").glob("*.npz"):
        arrays = np.load(g)
        lengths = {len(arrays[k]) for k in arrays.files if re.match(r"s\d+_", k)}
        assert lengths == {150}  # everything kept is aligned with the shots
        assert ("s1_member_error" in arrays.files) == (g.stem != damaged)
    with open(cfg.run_dir / "summary.csv") as fh:
        assert {int(r["shots"]) for r in csv.DictReader(fh)} == {150}
