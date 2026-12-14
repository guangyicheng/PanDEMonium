"""End-to-end: real sinter collections on two tiny surface-code circuits."""

import csv

import pytest
import sinter

from perturbation_bp.config import load_config
from perturbation_bp.run import _budget, merge, parse_shard, plan_units, run, select_circuits, shard_units

from conftest import write_config


def read_summary(cfg):
    with open(cfg.run_dir / "summary.csv") as f:
        return list(csv.DictReader(f))


def test_local_run_and_merge(tmp_path, circuit_dir):
    cfg = load_config(write_config(tmp_path / "c.toml", circuit_dir, tmp_path / "results"))
    run(cfg, workers=2)
    merge(cfg)

    rows = read_summary(cfg)
    assert len(rows) == 2 * 3  # circuits x setups
    assert [r["setup"] for r in rows[:3]] == ["ms", "ms_ens3", "bposd"]  # config order
    for r in rows:
        assert int(r["shots"]) == 200
        assert r["code"] == "rotated_surface_code" and r["memory"] == "X"
        assert 0 <= float(r["logical_error_rate"]) <= 1
        assert float(r["mean_iterations"]) >= 1
        assert float(r["seconds"]) > 0
    ens = [r for r in rows if r["setup"] == "ms_ens3"]
    assert all(r["ensemble_size"] == "3" for r in ens)
    # All members' iterations add up to at least the winner's.
    assert all(float(r["mean_member_iterations"]) >= float(r["mean_iterations"]) for r in ens)
    assert all(float(r["valid_rate"]) == 1.0 for r in rows if r["setup"] == "bposd")

    stats = sinter.read_stats_from_csv_files(cfg.run_dir / "stats.csv")
    assert {s.decoder for s in stats} == {"ms", "ms_ens3", "bposd"}


def test_perturbation_distributions_run_end_to_end(tmp_path, circuit_dir):
    extra = "".join(
        f'\n[[setups]]\nname = "{name}"\ndecoder = "ms"\nensemble_size = 3\nperturb_size = 1e-2\n{line}\n'
        for name, line in [("ms_ens3_down", "perturb_range = [-1, 0]"),
                           ("ms_ens3_normal", 'perturb_dist = "normal"')])
    cfg = load_config(write_config(tmp_path / "c.toml", circuit_dir, tmp_path / "results",
                                   max_shots=100, collection='mode = "paired"', extra=extra))
    run(cfg, workers=2)
    merge(cfg)
    assert {r["setup"]: r["perturb_dist"] for r in read_summary(cfg)} == {
        "ms": "", "ms_ens3": "uniform(-1 1)", "bposd": "",
        "ms_ens3_down": "uniform(-1 0)", "ms_ens3_normal": "normal(0 1)"}


def test_shards_and_pieces_add_up_and_resume(tmp_path, circuit_dir):
    cfg = load_config(write_config(tmp_path / "c.toml", circuit_dir, tmp_path / "results",
                                   max_shots=150, pieces=2))
    for i in range(3):
        run(cfg, workers=1, shard=(i, 3))
    merge(cfg)
    first = {(r["error_rate"], r["setup"]): int(r["shots"]) for r in read_summary(cfg)}
    assert len(first) == 6
    assert set(first.values()) == {2 * 75}

    run(cfg, workers=1, shard=(1, 3))  # resubmitting a finished shard adds nothing
    merge(cfg)
    assert {(r["error_rate"], r["setup"]): int(r["shots"]) for r in read_summary(cfg)} == first


def test_merge_ignores_rows_from_changed_setups(tmp_path, circuit_dir, capsys):
    out = tmp_path / "results"
    before = load_config(write_config(tmp_path / "a.toml", circuit_dir, out, max_shots=50))
    run(before, workers=2)
    after = load_config(write_config(tmp_path / "b.toml", circuit_dir, out, max_shots=50, ms_max_iter=31))
    merge(after)
    assert "ignoring 4 row(s)" in capsys.readouterr().out  # ms and ms_ens3, two circuits each
    assert {r["setup"] for r in read_summary(after)} == {"bposd"}


def test_sharding_helpers(tmp_path, circuit_dir):
    cfg = load_config(write_config(tmp_path / "c.toml", circuit_dir, tmp_path, pieces=2))
    units = plan_units(cfg, select_circuits(cfg))
    assert len(units) == 2 * 3 * 2
    shards = [shard_units(units, i, 5) for i in range(5)]
    assert sorted(id(u) for s in shards for u in s) == sorted(id(u) for u in units)
    assert parse_shard("3/16") == (3, 16)
    for bad in ("16/16", "a/b", "3"):
        with pytest.raises(ValueError):
            parse_shard(bad)
    assert _budget(1001, 2, 2) == 1001 and _budget(1001, 2, 1) == 501 and _budget(None, 2, 1) is None
