"""Paired mode: config, stop rules, and real sinter runs on tiny circuits."""

import csv
import shutil

import numpy as np
import pytest

from perturbation_bp.config import load_config
from perturbation_bp.paired import stop_errors
from perturbation_bp.run import merge, run

from conftest import write_config

PAIRED = 'mode = "paired"\nbatch_seconds = 0.05'
# A second setup identical to "ms": if both see the same shots, they must
# produce identical per-shot results -- which is what proves the pairing.
MS_COPY = '[[setups]]\nname = "ms_copy"\ndecoder = "ms"'


def paired_config(tmp_path, circuit_dir, **kw):
    kw.setdefault("collection", PAIRED)
    kw.setdefault("extra", MS_COPY)
    return load_config(write_config(tmp_path / "c.toml", circuit_dir, tmp_path / "results",
                                    max_shots=kw.pop("max_shots", 150), **kw))


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Config and stop rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("collection, match", [
    ('mode = "bogus"', "mode must be"),
    ('stop_rule = "any"', "only apply with mode"),
    ('mode = "paired"\nstop_rule = "nope"', "stop_rule must be"),
    ('mode = "paired"\nstop_rule = "shots"\nmax_errors = 10', "never stops on errors"),
    ('mode = "paired"\nbatch_seconds = 0', "positive number"),
    ('mode = "paired"\nsave_shots = 1', "true or false"),
])
def test_paired_config_errors(tmp_path, collection, match):
    with pytest.raises(ValueError, match=match):
        load_config(write_config(tmp_path / "c.toml", tmp_path, tmp_path, collection=collection))


def test_paired_config_accepts_setup_name_as_stop_rule(tmp_path):
    cfg = load_config(write_config(tmp_path / "c.toml", tmp_path, tmp_path,
                                   collection='mode = "paired"\nstop_rule = "bposd"'))
    assert cfg.paired and cfg.stop_rule == "bposd" and cfg.save_shots and cfg.batch_seconds == 300


def test_paired_id_tracks_what_is_measured(tmp_path):
    def pid(**kw):
        return load_config(write_config(tmp_path / "c.toml", tmp_path, tmp_path, **kw)).paired_id
    base = pid(collection='mode = "paired"')
    assert pid(collection='mode = "paired"', ms_max_iter=31) != base          # a decoder changed
    assert pid(collection='mode = "paired"\nstop_rule = "any"') != base      # errors mean something else
    # Storage settings don't change what the data means.
    assert pid(collection='mode = "paired"\nbatch_seconds = 7\nsave_shots = false') == base


def test_stop_errors():
    fail = np.array([[1, 1, 1], [1, 0, 1], [0, 0, 0], [0, 1, 0]], dtype=bool)
    names = ["a", "b", "c"]
    assert stop_errors(fail, "every", names) == 1
    assert stop_errors(fail, "any", names) == 3
    assert stop_errors(fail, "b", names) == 2
    assert stop_errors(fail, "shots", names) == 0


# --------------------------------------------------------------------------- #
# Real runs
# --------------------------------------------------------------------------- #
def test_paired_run_end_to_end(tmp_path, circuit_dir):
    cfg = paired_config(tmp_path, circuit_dir)
    run(cfg, workers=2)
    merge(cfg)

    rows = read_csv(cfg.run_dir / "summary.csv")
    assert len(rows) == 2 * 4  # circuits x setups
    assert {int(r["shots"]) for r in rows} == {150}  # every setup saw every shot

    batch_files = list((cfg.run_dir / "shots").glob("*/batch-*.npz"))
    assert len(batch_files) > 2  # short batches -> several files
    assert not list((cfg.run_dir / "shots").rglob("*.tmp"))  # nothing half-written left behind

    for f in (cfg.run_dir / "per_shot").glob("*.npz"):
        z = np.load(f)
        # ms (setup 0) and ms_copy (setup 3) are the same decoder: identical
        # results on every shot means identical shots.
        assert np.array_equal(z["s0_iterations"], z["s3_iterations"])
        assert np.array_equal(z["s0_error"], z["s3_error"])
        assert z["s1_member_iterations"].shape == (150, 3)  # ms_ens3 has 3 members
        assert z["dets"].shape == (150, 3)  # 24 detectors, packed into 3 bytes

    # Totals in summary.csv are exactly the per-shot data.
    summary = {(r["error_rate"], r["setup"]): r for r in rows}
    for f in (cfg.run_dir / "per_shot").glob("*.npz"):
        z = np.load(f)
        p = next(r["error_rate"] for r in rows if r["error_rate"] in f.name)
        assert int(summary[(p, "ms")]["errors"]) == int(z["s0_error"].sum())

    pairs = read_csv(cfg.run_dir / "paired.csv")
    assert len(pairs) == 2 * 6  # circuits x C(4, 2)
    same = [r for r in pairs if (r["setup_a"], r["setup_b"]) == ("ms", "ms_copy")]
    assert all(r["only_a_failed"] == r["only_b_failed"] == "0" for r in same)
    assert all(float(r["mean_iteration_diff"]) == 0.0 for r in same)


def test_merge_treats_files_as_ground_truth(tmp_path, circuit_dir, capsys):
    cfg = paired_config(tmp_path, circuit_dir)
    run(cfg, workers=2)
    merge(cfg)
    capsys.readouterr()

    # A batch written but never recorded by sinter -- what an interrupted run leaves.
    f = sorted((cfg.run_dir / "shots").glob("*/batch-*.npz"))[0]
    extra_shots = len(np.load(f)["s0_iterations"])
    shutil.copy(f, f.with_name(f.name.replace("batch-", "batch-copy-")))
    merge(cfg)
    assert "more shot(s) than sinter recorded" in capsys.readouterr().out
    totals = sorted(int(r["shots"]) for r in read_csv(cfg.run_dir / "summary.csv") if r["setup"] == "ms")
    assert totals == sorted([150, 150 + extra_shots])


def test_merge_ignores_files_from_other_setups(tmp_path, circuit_dir, capsys):
    cfg = paired_config(tmp_path, circuit_dir, max_shots=40)
    run(cfg, workers=2)
    changed = paired_config(tmp_path, circuit_dir, max_shots=40, ms_max_iter=31)
    with pytest.raises(FileNotFoundError, match="match the current config"):
        merge(changed)
    assert "ignoring" in capsys.readouterr().out


def test_rerun_adds_no_batches(tmp_path, circuit_dir):
    cfg = paired_config(tmp_path, circuit_dir, max_shots=40)
    run(cfg, workers=2)
    before = sorted(p.name for p in (cfg.run_dir / "shots").rglob("batch-*.npz"))
    run(cfg, workers=2)  # everything already collected: sinter resumes and stops
    assert sorted(p.name for p in (cfg.run_dir / "shots").rglob("batch-*.npz")) == before
