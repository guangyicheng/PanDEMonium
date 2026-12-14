"""Replay: decoding saved shots, from a paired run or from external stim files."""

import csv
import shutil

import numpy as np
import pytest
import stim

from perturbation_bp.config import load_config
from perturbation_bp.decoders import dem_to_matrices
from perturbation_bp.ensemble import build_runner
from perturbation_bp.replay import chunk_seed, load_replay_config, merge_replay, run_replay
from perturbation_bp.run import merge, run

from conftest import surface_circuit, write_config

SHOTS = 120
# Same parameters as the source config's "ms" decoder and "ms_ens3" ensemble
# (conftest.write_config, experiment seed 5).  The numpy decoder has no
# randomness, so replaying it must reproduce the source's results exactly.
NEW_SETUPS = """
[decoders.ms]
backend = "numpy"
method = "min_sum"
alpha = 0.9
max_iter = 30

[[setups]]
name = "ms_again"
decoder = "ms"

[[setups]]
name = "ms_ens3_again"
decoder = "ms"
ensemble_size = 3
perturb_size = 1e-2
seed = 5
"""


@pytest.fixture
def source(tmp_path, circuit_dir):
    """A finished paired run with saved shots: setups ms, ms_ens3, bposd."""
    cfg = load_config(write_config(tmp_path / "source.toml", circuit_dir, tmp_path / "results",
                                   max_shots=SHOTS, collection='mode = "paired"\nbatch_seconds = 0.05'))
    run(cfg, workers=2)
    merge(cfg)
    return cfg


def replay_config(tmp_path, shots_table, setups=NEW_SETUPS, name="rp"):
    path = tmp_path / f"{name}.toml"
    path.write_text(f"""
[experiment]
name = "{name}"
output_dir = "{tmp_path / 'results'}"

{shots_table}

{setups}
""")
    return load_replay_config(path)


def source_replay(tmp_path, source, chunk_shots=25, **kw):
    return replay_config(tmp_path, f'[shots]\nsource = "{source.run_dir}"\nchunk_shots = {chunk_shots}', **kw)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Replaying a paired run
# --------------------------------------------------------------------------- #
def test_replay_reproduces_and_extends_the_source(tmp_path, source):
    cfg = source_replay(tmp_path, source)
    run_replay(cfg, workers=2)
    merge_replay(cfg)

    rows = read_csv(cfg.run_dir / "summary.csv")
    assert {r["setup"] for r in rows} == {"ms", "ms_ens3", "bposd", "ms_again", "ms_ens3_again"}
    assert {int(r["shots"]) for r in rows} == {SHOTS}  # copied and new, same shots

    for f in (cfg.run_dir / "per_shot").glob("*.npz"):
        z = np.load(f)
        # s0..s2 are copied from the source; s3, s4 are new.  Identical
        # deterministic decoders on identical shots must agree exactly --
        # which also proves the copied results are aligned shot for shot.
        for copied, new in ((0, 3), (1, 4)):
            for key in ("iterations", "error", "valid", "converged"):
                assert np.array_equal(z[f"s{copied}_{key}"], z[f"s{new}_{key}"]), (copied, key)
        for key in ("member_iterations", "member_error", "winner"):
            assert np.array_equal(z[f"s1_{key}"], z[f"s4_{key}"]), key
        assert z["dets"].shape == (SHOTS, 3) and z["obs"].shape == (SHOTS, 1)

    pairs = read_csv(cfg.run_dir / "paired.csv")
    same = [r for r in pairs if (r["setup_a"], r["setup_b"]) == ("ms", "ms_again")]
    assert same and all(r["only_a_failed"] == r["only_b_failed"] == "0" for r in same)
    assert any(r["setup_b"] == "ms_again" and r["setup_a"] == "bposd" for r in pairs)  # old vs new
    assert read_csv(cfg.run_dir / "sub_ensembles.csv")  # ensembles reconstruct, copied and new


def test_shards_partial_merge_and_resume(tmp_path, source, capsys):
    cfg = source_replay(tmp_path, source)
    run_replay(cfg, workers=2, shard=(0, 2))
    merge_replay(cfg)
    assert "replayed so far" in capsys.readouterr().out
    per_circuit = {}
    for r in read_csv(cfg.run_dir / "summary.csv"):
        per_circuit.setdefault(r["error_rate"], set()).add(int(r["shots"]))
    # Within a circuit, copied and new setups are sliced to the same shots.
    # (Circuits can differ: a shard holds different numbers of each one's chunks.)
    assert all(len(s) == 1 and next(iter(s)) < SHOTS for s in per_circuit.values())

    run_replay(cfg, workers=2, shard=(1, 2))
    files = {p: p.stat().st_mtime_ns for p in (cfg.run_dir / "replay").rglob("chunk-*.npz")}
    run_replay(cfg, workers=2, shard=(0, 2))  # already done: nothing is redecoded
    assert "0 to decode" in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in files} == files
    merge_replay(cfg)
    assert {int(r["shots"]) for r in read_csv(cfg.run_dir / "summary.csv")} == {SHOTS}


def test_refuses_when_the_source_changes(tmp_path, source):
    cfg = source_replay(tmp_path, source)
    run_replay(cfg, workers=2)
    # The source gains shots after the replay -- as if topped up.
    f = sorted((source.run_dir / "shots").glob("*/batch-*.npz"))[0]
    shutil.copy(f, f.with_name(f.name.replace("batch-", "batch-extra-")))
    with pytest.raises(ValueError, match="decoded different shots"):
        merge_replay(cfg)


def test_refuses_a_changed_chunk_size(tmp_path, source):
    run_replay(source_replay(tmp_path, source, chunk_shots=25), workers=2, shard=(0, 2))
    with pytest.raises(ValueError, match="chunk size"):
        run_replay(source_replay(tmp_path, source, chunk_shots=30), workers=2)


def test_new_setup_names_must_differ_from_the_source(tmp_path, source):
    clash = NEW_SETUPS.replace('name = "ms_again"', 'name = "ms"')
    with pytest.raises(ValueError, match="already exist in the source run"):
        run_replay(source_replay(tmp_path, source, setups=clash), workers=1)


# --------------------------------------------------------------------------- #
# Seeded decoders
# --------------------------------------------------------------------------- #
# Relay-BP alone and as an ensemble.  stop_nconv = 3 keeps relay running legs
# past its first solution, so its random memory strengths shape every shot.
RELAY_SETUPS = """
[decoders.relay]
backend = "{backend}"
pre_iter = 10
set_max_iter = 10
num_sets = 20
stop_nconv = 3
seed = {seed}

[[setups]]
name = "relay"
decoder = "relay"

[[setups]]
name = "relay_ens2"
decoder = "relay"
ensemble_size = 2
perturb_size = 1e-3
"""


def test_chunk_seeds_differ_by_seed_circuit_and_chunk():
    seeds = [chunk_seed(s, key, i) for s in (0, 1) for key in ("a", "b") for i in range(3)]
    assert len(set(seeds)) == len(seeds)
    assert chunk_seed(0, "a", 1) == chunk_seed(0, "a", 1)


@pytest.mark.parametrize("backend", ["relay", "relay_rust"])
def test_seeded_decoders_do_not_depend_on_workers_or_shards(tmp_path, source, backend):
    if backend == "relay_rust":
        pytest.importorskip("relay_bp", reason="the Rust relay_bp package is not installed")

    def replay(name, seed, workers, shards):
        cfg = source_replay(tmp_path, source, name=name,
                            setups=RELAY_SETUPS.format(backend=backend, seed=seed))
        for shard in shards:
            run_replay(cfg, workers=workers, shard=shard)
        merge_replay(cfg)
        return {f.name: dict(np.load(f)) for f in (cfg.run_dir / "per_shot").glob("*.npz")}

    one = replay("one", seed=0, workers=1, shards=[None])
    split = replay("split", seed=0, workers=2, shards=[(1, 2), (0, 2)])
    other = replay("other", seed=1, workers=1, shards=[None])
    # s0..s2 are the source's setups; relay is s3 and relay_ens2 s4.
    for f in one:
        for key in ("s3_iterations", "s3_error", "s4_iterations", "s4_member_iterations", "s4_error"):
            assert np.array_equal(one[f][key], split[f][key]), (f, key)
    # Not vacuous: the random draws matter, and the decoder's seed picks them.
    assert any(not np.array_equal(one[f]["s3_iterations"], other[f]["s3_iterations"]) for f in one)


def test_refuses_to_mix_chunks_from_before_per_chunk_seeding(tmp_path, source, capsys):
    cfg = source_replay(tmp_path, source, setups=RELAY_SETUPS.format(backend="relay", seed=0))
    run_replay(cfg, workers=2)
    chunks = sorted((cfg.run_dir / "replay").rglob("chunk-*.npz"))

    def make_legacy(path):  # as written before per-chunk seeding: no "rng" entry
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files if k != "rng"}
        np.savez(path, **arrays)

    make_legacy(chunks[0])
    with pytest.raises(ValueError, match="per-chunk seeding"):
        merge_replay(cfg)
    with pytest.raises(ValueError, match="per-chunk seeding"):
        run_replay(cfg, workers=1)

    for path in chunks[1:]:
        make_legacy(path)
    merge_replay(cfg)  # every chunk from before: still merges, with a note
    assert "before per-chunk seeding" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# External shots
# --------------------------------------------------------------------------- #
def write_external(tmp_path, p=0.008, dets_format="01", obs_format="b8"):
    """Stim-format shot files plus their DEM, from a known sample."""
    circuit = surface_circuit(p)
    dets, obs = circuit.compile_detector_sampler(seed=11).sample(SHOTS, separate_observables=True)
    d, o, m = tmp_path / f"dets.{dets_format}", tmp_path / f"obs.{obs_format}", tmp_path / "model.dem"
    stim.write_shot_data_file(data=dets, path=str(d), format=dets_format,
                              num_detectors=circuit.num_detectors)
    stim.write_shot_data_file(data=obs, path=str(o), format=obs_format,
                              num_observables=circuit.num_observables)
    dem = circuit.detector_error_model(decompose_errors=False)
    dem.to_file(m)
    return d, o, m, dets, obs, dem


def test_external_shots_match_direct_decoding(tmp_path):
    d, o, m, dets, obs, dem = write_external(tmp_path)
    cfg = replay_config(tmp_path, f"""
[shots]
chunk_shots = 40

[[shots.external]]
dets = "{d}"
dets_format = "01"
obs = "{o}"
dem = "{m}"
metadata = {{ code = "surface_d3", error_rate = 0.008 }}
""")
    run_replay(cfg, workers=2)
    merge_replay(cfg)

    # Decode the same shots directly, outside replay, and compare per shot.
    H, priors, obs_matrix = dem_to_matrices(dem)
    direct = build_runner(H, priors, cfg.setups[0].spec, None)
    errors = []
    for s, f in zip(dets.astype(np.uint8), obs):
        r = direct.decode(s)
        predicted = ((obs_matrix @ r.correction.astype(np.int64)) & 1).astype(bool)
        errors.append(not r.valid or not np.array_equal(predicted, f))
    z = np.load(next((cfg.run_dir / "per_shot").glob("*.npz")))
    assert np.array_equal(z["s0_error"], np.array(errors))
    assert sum(errors) > 0  # the comparison was not vacuous

    rows = {r["setup"]: r for r in read_csv(cfg.run_dir / "summary.csv")}
    assert set(rows) == {"ms_again", "ms_ens3_again"}  # no source setups to copy
    assert int(rows["ms_again"]["shots"]) == SHOTS
    assert int(rows["ms_again"]["errors"]) == sum(errors)
    assert rows["ms_again"]["code"] == "surface_d3"


def test_observable_flips_are_mandatory(tmp_path):
    d, o, m, *_ = write_external(tmp_path)
    with pytest.raises(ValueError, match="'obs' is required"):
        replay_config(tmp_path, f'[shots]\n\n[[shots.external]]\ndets = "{d}"\ndem = "{m}"')


def test_shot_counts_must_agree(tmp_path):
    d, o, m, *_ = write_external(tmp_path)
    short = tmp_path / "short.b8"
    circuit = surface_circuit(0.008)
    stim.write_shot_data_file(data=np.zeros((SHOTS // 2, circuit.num_observables), bool),
                              path=str(short), format="b8", num_observables=circuit.num_observables)
    cfg = replay_config(tmp_path, f'[shots]\n\n[[shots.external]]\ndets = "{d}"\ndets_format = "01"\n'
                                  f'obs = "{short}"\ndem = "{m}"')
    with pytest.raises(ValueError, match="shots but"):
        run_replay(cfg, workers=1)
