# PanDEMonium

Code and data for *PanDEMonium: Parallel Perturbed Detector Error Models for Fast and
Accurate Decoding in Quantum Error Correction*, by Nicholas S. DiBrita, Ben Lindenbaum,
Jason Ludmir, David A. Román-García, Jack Lange and Tirthak Patel
([arXiv:2612.17800](https://arxiv.org/abs/2612.17800)).

PanDEMonium wraps a belief-propagation (BP) decoder in an ensemble: N copies of
the decoder each run on the same syndrome with the error priors perturbed in a
fixed random direction, and the first copy whose correction reproduces the
syndrome wins. This repository holds the benchmark harness used for every
simulation in the paper (`perturbation_bp`, built on stim and sinter), the
configs and circuits of every run, the aggregated results, the scripts that make
the paper's figures, and the hardware experiments (IQM and Quantinuum).

## Contents

```
perturbation_bp/   the benchmark harness (python -m perturbation_bp ...)
configs/           one config per run in the paper; configs/seeds/ replays them with direction seeds 2 and 3
circuits/          the stim circuits those configs select
results/           aggregated results of every run (summary.csv, paired.csv, sub_ensembles.csv, ...)
plotting/          the paper's figure scripts (plotting/paper_versions/) and shared style
figures/           the paper's figures as published, and tex_numbers.txt (the numbers quoted in the text)
hardware/          IQM and Quantinuum: syndrome data ready to decode, decoding configs, results (see hardware/README.md)
baselines/gari/    runs the GARI-NMS decoder on a run's saved shots
tests/
```

## Install

Python 3.11+ (for `tomllib`).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # ~20 s
```

Tested with Python 3.12, stim 1.16.0, sinter 1.16.0, ldpc 2.4.1, relay-bp 0.2.2,
numpy 2.5, scipy 1.18, pandas 3.0 and matplotlib 3.11.

`relay-bp` (the Rust decoders) is what makes the large BB circuits affordable. It
ships wheels for common CPython/platform combinations; if none matches yours, pip
builds it from source, which needs a Rust toolchain. To check it:

```bash
python -c "import relay_bp; print('ok')"
```

The figure scripts typeset in Linux Libertine, the paper's font, and stop if it is
missing: install TeX Live's `libertine` package, with `kpsewhich` on the `PATH`.

## Reproducing the paper

### Results

`results/` holds the aggregated output of every run in the paper, one folder per
run, with the `config.toml` it ran with (see [Output](#output) for the files).

Each run folder also holds the run's per-shot data (`per_shot/*.npz`), which the
figure scripts read. Three of these files are not included, because they exceed
GitHub's 100 MiB file-size limit: the per-shot data of
`relay_ler/surface_d7_ler_p0.002`, `seeds/relay_ler/surface_d7_ler_p0.002_s2-3` and
`seeds/relay_ler/bb72_ler_p0.002_s2-3`. The hardware runs carry no per-shot data:
their inputs are small enough to include, so their per-shot results come from
rerunning the decoding (see [`hardware/README.md`](hardware/README.md)).

### Figures

Each script prints the numbers behind its figure. With `--seeded`, each point is
the mean over perturbation-direction seeds 1-3, and the figure goes to
`seeded_paper_plots/`. Without it, the script uses seed 1 only and writes to
`paper_plots/`. `figures/` holds the published versions: seeded wherever seed runs
exist, which is all but the precision, distributions and hardware figures.

```bash
python plotting/paper_versions/plot_relay.py --seeded
```

| figure (`figures/`) | script (`plotting/paper_versions/`) | runs (`results/`) |
|---|---|---|
| `ler_iterations`, `ler_iteration_limit`, `ensemble_size` | `plot_ler_iterations.py`, `plot_ler_iteration_limit.py`, `plot_ensemble_size.py` | `surface/surface_bp`, `color/color_bp`, `bp_ler/*`, `pilots/pilot_bb288_bp` |
| `bb72_relay`, `surface_relay`, `color_relay` | `plot_relay.py` | `relay_ler/*` |
| `bb72_bposd` | `plot_bposd.py` | `relay_compare/*` |
| `bb72_decoders`, `bb72_iterations` | `plot_bb72_decoders.py`, `plot_bb72_iterations.py` | `relay_compare/*`, `relay_ler/bb72_ler_*`, `gari/*` |
| `gari/*` | `plot_gari.py` | `gari/*`, `relay_ler/bb72_ler_*` |
| `precision` | `plot_precision.py` | `precision/*` |
| `distributions` | `plot_distributions.py` | `surface_dist_sweep/*` |
| `tex_numbers.txt` | `headline_numbers.py` | as the figures above |
| `hardware/*` | `replay` on `hardware/*/configs/*.toml`, then `hardware/summarize.py` and `hardware/plot_hardware.py` | `hardware/iqm/results/iqm`, `hardware/quantinuum/results/quantinuum` |

With `--seeded`, every run that has seed replays is read together with its
counterpart in `results/seeds/`.

The BP+OSD runs (`relay_compare/*` and their seed replays) and the hardware runs carry
corrected iteration counts. The `ldpc` library skips BP on an all-zero syndrome without
resetting its iteration counter, and the harness at first recorded that stale count.
The simulation runs were patched afterwards (`FIX_NOTE.md` in each says how) and the
hardware runs decoded again; corrections and error rates were never affected. The
harness now records 1 iteration for these shots, so a rerun needs no fix.

### Rerunning the simulations

Every run has a config in `configs/`, and each config starts with one sentence
saying what it runs:

```bash
python -m perturbation_bp run configs/bb72_ler/p0.003.toml          # writes results/relay_ler/bb72_ler_p0.003
python -m perturbation_bp replay configs/seeds/bb72_ler/p0.003.toml # seeds 2 and 3, on that run's saved shots
```

A seed replay needs its source run's saved shots (`shots/`), which a paired run
writes as it goes. Runs take from a few core-hours to several hundred; see
[On several machines](#on-several-machines) to spread one over a cluster.

The GARI-NMS baseline (Maan, Garcia-Herrero, Paler and Savin, arXiv:2510.14060)
uses its authors' C decoder from
[github.com/astra-decoders/gari-nms](https://github.com/astra-decoders/gari-nms).
It decodes a paired run's saved shots: those of `relay_ler/bb72_ler_*` for
p = 0.002-0.004, and those of `configs/bb72_gari_shots/` for p = 0.005-0.009.

```bash
make -C baselines/gari GARI_NMS=/path/to/gari-nms       # gcc + OpenMP on Linux
python baselines/gari/run_gari.py results/relay_ler/bb72_ler_p0.003
```

Each output records the gari-nms commit it used, in `gari.json`.

### Hardware

See [`hardware/README.md`](hardware/README.md).

## Using the harness

The harness benchmarks belief-propagation decoders, plain and wrapped in a
prior-perturbation ensemble, on stim circuits. It uses
[sinter](https://pypi.org/project/sinter/) to spread the work over CPU cores, and
shards to spread it over several machines. For each (circuit, decoder setup) pair
it measures the logical error rate, mean BP iterations per decode, convergence
and validity rates, and decode time.

### Adding circuits

Drop `.stim` files anywhere under `circuits/` (or any folder). Metadata is read from
the filename, in sinter's `key=value` style:

```
circuit=bicycle_bivariate_18_4_3_memory_X,distance=3,rounds=3,error_rate=0.008,noise_model=uniform_circuit,basis=CX,A=x+1+y,B=x+1+xy^2.stim
```

Numbers are parsed as numbers. A `circuit` value of the form `<code>_memory_<basis>`
also yields `code` (`bicycle_bivariate_18_4_3`) and `memory` (`X`, `Z`, `choi_XZ`).

A file whose name doesn't follow this pattern can have a sidecar JSON next to it
(`foo.stim` + `foo.json`) holding its metadata. Without one it is still usable,
identified by its file name, with a warning.

To see what was detected, write a manifest:

```bash
python -m perturbation_bp manifest circuits/bicycle_bivariate           # -> circuits/bicycle_bivariate/manifest.json
python -m perturbation_bp manifest circuits/bicycle_bivariate --stats   # also detector/mechanism counts
```

Runs scan folders directly, so the manifest is optional — it is a catalog, not an input
you have to keep in sync (though a config may list a manifest in `paths`).

### Configuring an experiment

See [`configs/example.toml`](configs/example.toml) for an annotated example, which
runs in about two minutes on the small [[18,4,3]] code. In short:

```toml
[experiment]
name = "bb18_relay"            # results go to results/bb18_relay/
seed = 1                       # ensemble perturbation directions

[circuits]
paths = ["circuits/bicycle_bivariate"]
code = "bicycle_bivariate_18_4_3"      # any other key filters on filename metadata;
memory = ["X", "Z"]                    # lists accepted, strings are globs
error_rate = [0.002, 0.004]

[collection]
max_shots = 10000              # per (circuit, setup) pair
max_errors = 100               # optional early stop
pieces = 1                     # split each pair into N pieces, to spread it over several jobs

[decoders.relay]               # how to decode once: backend + constructor params
backend = "relay_rust"         # numpy | ldpc | relay | relay_rust | minsum_rust
gamma0 = 0.15
num_sets = 300
# ...

[[setups]]                     # what gets benchmarked
name = "relay"
decoder = "relay"

[[setups]]
name = "relay_ens8_1e-3"
decoder = "relay"
ensemble_size = 8              # best of 8 perturbed copies
perturb_size = 1e-3            # priors + 1e-3 * U(-1, 1)
```

Every setup runs on every selected circuit. Unknown keys anywhere are errors, so a
typo in a decoder parameter fails immediately rather than silently using a default.

**Backends.**

| `backend` | what it is |
|---|---|
| `relay_rust` | Relay-BP from the Rust `relay_bp` package — **use this for real runs** |
| `minsum_rust` | plain min-sum BP from the same package (mem-BP / MSL-BP in the Relay-BP paper) |
| `relay` | Python clone of Relay-BP (arXiv:2506.01779), the readable reference, and the only relay with OSD |
| `ldpc` | the `ldpc` library's BP / BP-OSD |
| `numpy` | hand-rolled BP, sum-product or min-sum, optional OSD (dense, so small codes only) |

The Rust backends decode ~3.5× faster per shot than the Python clone (measured on
[[144,12,12]] at p=0.003: 1.84 s/shot vs 6.45 s/shot, f64), and `dtype = "f32"` is
~25% faster again. They also offer fixed-point integer types (`i8`…`i64`, `fixed`) for
modelling hardware; those need `data_scale_value` ≥ 1, since it is a fixed-point
scale that would otherwise truncate to zero and make the Rust code divide by zero.

The Python clone's deliberate divergences from the Rust implementation are listed in
`perturbation_bp/decoders/relay.py`; `tests/test_relay_rust.py` checks the two agree
on most shots given identical gammas (not bit-for-bit — float summation order differs).

**Ensembles** run `ensemble_size` copies of the decoder on priors perturbed by fixed
random directions and keep the syndrome-valid member with the fewest iterations. The
directions depend only on `seed`, so setups differing only in `perturb_size` share them.

**Perturbation distributions.** Member *j* decodes with priors
`clip(p + perturb_size * u_j)`, where `u_j` is drawn per mechanism from `U(-1, 1)` by
default. A setup can draw it from another distribution:

```toml
[[setups]]
name          = "relay_ens8_1e-3_down"
decoder       = "relay"
ensemble_size = 8
perturb_size  = 1e-3
perturb_range = [-1, 0]      # uniform on [-1, 0]: priors only ever decrease
# perturb_dist = "normal"    # or the standard normal, which takes no range
```

`perturb_dist` is `"uniform"` (the default, on `perturb_range`, default `[-1, 1]`) or
`"normal"`. Smaller ensembles are still prefixes of larger ones for every distribution.
At a given seed the uniform ranges are exact shifts of the same draws (`U(0, 1)` is
`(U(-1, 1) + 1) / 2`), so comparing ranges changes only the range. The default is never
stored, so setups that leave it out keep their `setup_id` and their results.
`summary.csv` names each ensemble's distribution in `perturb_dist`.

### Running

```bash
python -m perturbation_bp plan configs/example.toml     # what would run; nothing is decoded
python -m perturbation_bp run  configs/example.toml     # run everything locally, then merge (~2 min on 8 cores)
```

`run` uses cpu_count - 1 workers by default (`--workers N` to change). Interrupt and
re-run at any time: sinter resumes from `results/<name>/sinter/*.csv`.

### On several machines

sinter runs on one machine. To use several, the work is split into *units* —
(circuit, setup, piece) — and spread round-robin over N shards, one per job (for
example, the tasks of a Slurm array, with the array index as the shard):

```bash
python -m perturbation_bp plan CONFIG --shards 16              # check the split
python -m perturbation_bp run CONFIG --shard 0/16 --workers 64  # one job per shard: 0/16 ... 15/16
python -m perturbation_bp merge CONFIG                         # once every shard has finished
```

Each shard writes its own CSV; `merge` adds them up. Shots are independent samples, so
pieces of one pair run on different nodes add up to the same statistics as one long
run (each piece's budget is `max_shots / pieces`, rounded up). Rerunning a shard
resumes — finished work is skipped, and a shard killed by a time limit continues
where it stopped. Set `pieces > 1` when a single (circuit, setup) pair is
too expensive for one node.

### Paired mode

By default each setup samples its own shots, and sinter keeps only totals. With

```toml
[collection]
mode = "paired"
```

every setup decodes the **same** shots, and each shot's result for every setup is kept.
Comparisons become paired — a hard shot is hard for every setup — which is far more
sensitive, and you get exact per-shot iteration counts, including every ensemble
member's. Every run in the paper is paired.

How it runs:

* **One sinter task per circuit.** Units are (circuit, piece), so sharding, pieces and
  resuming work exactly as before, with fewer, heavier units.
* **Batches of ~`batch_seconds` of work** (default 300). Each batch is written as one
  `.npz` file under `shots/`, atomically, *before* sinter records it.
* **A kill wastes compute but never loses data**: up to one batch per worker, plus
  sinter's own reporting lag of up to two minutes, gets redone on resume. So after a
  kill the files can hold *more* shots than sinter's CSV, never fewer — all valid,
  independent samples. `merge` therefore rebuilds every total from the files and reports
  any difference.

Settings (all in `[collection]`, paired mode only):

| setting | default | meaning |
|---|---|---|
| `stop_rule` | `"every"` | which shots count towards `max_errors`: `"every"` (all setups failed, so each reaches at least `max_errors`), `"any"`, a setup's name, or `"shots"` (never stop on errors) |
| `save_shots` | `true` | also store each shot's detection events and observable flips |
| `batch_seconds` | `300` | work per batch file: shorter means smoother progress but more files |

Trade-offs: every setup gets the same number of shots and the slowest one sets the
pace; each worker holds every setup's decoders at once (more memory); and sinter's
progress display updates once per batch.

**Smaller ensembles come free.** Perturbation directions are drawn in order from
the seed, so a k-member ensemble is exactly the first k members of a larger one
with the same seed and perturbation size. Paired mode records every member's
iterations, validity, convergence and logical error on every shot, so `merge`
reconstructs each ensemble at every size from 1 up to its own — iterations, total
work *and* error rates — into `sub_ensembles.csv`. One 8-member run therefore
answers "what would 4 members have done?" on identical shots, with no extra
compute. `paired.sub_ensemble` does the same per shot for custom analysis, and
`tests/test_sub_ensembles.py` checks it against real smaller-ensemble runs.

### Replay: decoding saved shots

`replay` decodes shots that already exist, instead of sampling new ones — either a
paired run's saved shots, so new decoders can be compared with the originals on
exactly the same shots, or syndromes from an external source. It has its own config;
see [`configs/replay_example.toml`](configs/replay_example.toml).

To try it, run the example, then replay its saved shots with one more decoder (about
two minutes in all):

```bash
python -m perturbation_bp run configs/example.toml
python -m perturbation_bp replay configs/replay_example.toml
```

`results/example_replay/paired.csv` then compares Rust min-sum BP with the example's
four setups, shot for shot. In general:

```bash
python -m perturbation_bp replay CONFIG --plan --shards 4   # what would be decoded
python -m perturbation_bp replay CONFIG                     # decode locally, then merge
python -m perturbation_bp replay CONFIG --shard 0/4         # or one job per shard: 0/4 ... 3/4
python -m perturbation_bp replay-merge CONFIG               # after the shards finish
```

* **From a paired run** (`[shots] source = "results/<run>"`, which must have used
  `save_shots = true`): the new setups decode the run's exact shots, and its own
  setups' per-shot results are copied into the output, so `summary.csv`, `paired.csv`
  and `sub_ensembles.csv` cover old and new together. Copying rather than re-decoding
  matters for relay, whose random memory strengths depend on decoding order. New setup
  names must differ from the source's.
* **From external files** (`[[shots.external]]`): detection events and observable
  flips in any stim format, plus the DEM to decode with — which can differ from the
  noise that produced the shots. **Observable flips are required**: without them a
  correction can be checked for validity but not for logical errors.

How it runs: the shots are split into fixed chunks (`chunk_shots`), each decoded
exactly once by a process pool — sinter isn't used, because it is built around
generating new shots rather than visiting a fixed set exactly once. Each chunk is
written atomically; a rerun skips chunks already on disk, so killed jobs resume.

Seeded decoders (relay, whose memory strengths are random) are built afresh for every
chunk, from a seed derived from the decoder's `seed`, the circuit and the chunk index.
A replay's results are therefore reproducible for a given `chunk_shots`, however its
chunks are spread over workers and shards, and no two chunks share a random stream.
To replay with other random draws, change the decoder's `seed` (and, for different
perturbation directions, the setup's or `[experiment]` `seed`) under new setup names.

Safety checks: replay confirms the circuit file matches the one that produced the
source shots (paired runs record a fingerprint of it), and every chunk records a
fingerprint of the exact shots it decoded — if the source changes afterwards, for
example a top-up and re-merge, `replay-merge` refuses rather than mis-align results.

### Output

`results/<name>/`:

| file | contents |
|---|---|
| `summary.csv` | one row per (circuit, setup): circuit metadata, `setup`, `backend`, `ensemble_size`, `perturb_size`, `perturb_dist`, `shots`, `errors`, `logical_error_rate`, `converged_rate`, `valid_rate`, `mean_iterations`, `mean_member_iterations`, `mean_member_iterations_max`, `seconds`, `seconds_per_shot`, `setup_id`, `decoder_params` |
| `stats.csv` | the same data in sinter's CSV format (one row per circuit x setup; works with `sinter plot`) |
| `config.toml` | copy of the config last used |
| `paired.csv` | paired mode: every pair of setups per circuit — errors each, shots only one failed, exact McNemar p-value, and the mean per-shot iteration difference with a 95% interval |
| `sub_ensembles.csv` | paired mode: every ensemble reconstructed at every size from 1 member to its full size — same columns as `summary.csv` |
| `per_shot/<circuit>.npz` | paired mode: every shot for one circuit, aligned across setups (`s{i}_*` is the i-th setup; `setups` lists their names) |
| `shots/<circuit>/batch-*.npz` | paired mode: raw per-shot batch files, the ground truth |
| `sinter/*.csv` | per-shard save/resume files |

This repository keeps the first six wherever a run has them (GARI runs have
`gari.json` in place of `config.toml`; three `per_shot/` files are left out for
size, see [Results](#results)). `shots/` and `sinter/` are working files and are
not included.

Definitions:

* A shot is a **logical error** if the correction doesn't reproduce the syndrome, or
  does but flips the wrong logical observables. `logical_error_rate` is per shot.
* `mean_iterations` — iterations per decode. For relay, summed over all legs. For an
  ensemble, the winning member's (the ensemble's latency if members run in parallel).
* `mean_member_iterations` — ensemble only: iterations summed over all members (total work).
* `mean_member_iterations_max` — ensemble only: the slowest member's iterations.
* `converged_rate` — BP converged (for an ensemble: any member). `valid_rate` — the
  correction reproduces the syndrome (differs from convergence only when OSD repairs a shot).
* `seconds` — summed over workers, so `seconds_per_shot` is the per-core cost of
  sampling plus decoding one shot. In paired mode it is each setup's own decode time;
  the shared sampling isn't attributed to any setup.
* `setup_id` fingerprints the decoder parameters and ensemble settings. Changing a
  parameter under the same setup name starts a fresh sinter task instead of mixing
  statistics; `merge` leaves out rows whose fingerprint no longer matches the config.

### Package layout

```
perturbation_bp/
  decoders/        bp.py (numpy BP, DEM -> sparse matrices), ldpc_backend.py, relay.py, relay_rust.py
  ensemble.py      single decoder / perturbation ensemble behind one decode() call
  circuits.py      filename metadata, sidecars, discovery, filters, manifests
  config.py        TOML loading and validation
  sampler.py       the sinter Sampler (one setup on one circuit)
  paired.py        paired mode: every setup on the same shots, batch files, read-back
  replay.py        decoding saved shots (a paired run's, or external stim files)
  run.py           units, shards, sinter.collect, merge, summary
  cli.py           python -m perturbation_bp {manifest,plan,run,merge,replay,replay-merge}
```

## License

Apache License 2.0; see [`LICENSE.txt`](LICENSE.txt).
