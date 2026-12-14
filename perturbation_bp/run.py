"""Plan, run and merge an experiment.

Work is split into *units*: one (circuit, setup, piece) triple each.  A piece is
``1/pieces`` of that pair's shot and error budget, so a large circuit can be
spread over several Slurm jobs.  Shots are independent samples, so pieces run
anywhere and add up to the same statistics as one long run.

* ``run`` with no shard runs every unit in one ``sinter.collect`` and merges.
* ``run --shard i/N`` runs units ``i, i+N, i+2N, ...`` -- one Slurm array task
  each.  Units of the same (circuit, setup) that land in one shard are folded
  into a single sinter task with their budgets added.
* ``merge`` combines every shard's CSV.  Pieces of one (circuit, setup) share a
  sinter strong id, so sinter adds their counts together.

Everything lives in ``<output_dir>/<name>/``: the config copy, one save/resume
CSV per shard under ``sinter/``, and the merged ``stats.csv`` / ``summary.csv``.
Re-running a shard resumes from its CSV, so a job killed by a time limit can be
resubmitted as-is.

In paired mode (see ``paired.py``) a unit is a (circuit, piece) pair instead --
every setup runs on every shot -- and the run also writes per-shot batch files
under ``shots/``.  ``merge`` then rebuilds all totals from those files and adds
``per_shot/`` (every shot, one file per circuit) and ``paired.csv``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import sinter

from .circuits import CircuitFile, discover, select
from .config import SETUP_KEYS, Config, Setup
from .ensemble import dist_label
from .paired import (PAIRED_DECODER, PAIRED_KEY, PairedSampler, load_batches, paired_rows,
                     shot_taskstats, sub_ensemble_rows, write_per_shot)
from .sampler import SetupSampler


@dataclass(frozen=True)
class Unit:
    circuit: CircuitFile
    setup: Setup | None  # None in paired mode: the unit runs every setup
    piece: int


def select_circuits(cfg: Config) -> list[CircuitFile]:
    circuits = select(discover(cfg.circuit_paths), cfg.circuit_filters)
    if not circuits:
        raise ValueError(
            f"no circuits under {cfg.circuit_paths} match the filters {cfg.circuit_filters}"
        )
    for c in circuits:
        clash = {*SETUP_KEYS, PAIRED_KEY} & set(c.metadata)
        if clash:
            raise ValueError(f"{c.path.name}: metadata uses reserved key(s) {sorted(clash)}")
    return circuits


def plan_units(cfg: Config, circuits: list[CircuitFile]) -> list[Unit]:
    # Pieces innermost, so round-robin sharding sends a pair's pieces to
    # different shards.
    setups = [None] if cfg.paired else cfg.setups
    return [
        Unit(circuit, setup, piece)
        for circuit in circuits
        for setup in setups
        for piece in range(cfg.pieces)
    ]


def parse_shard(text: str) -> tuple[int, int]:
    """``"3/16"`` -> ``(3, 16)``; shard indices run from 0 to N-1."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"shard must look like i/N, got {text!r}") from None
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"shard index must satisfy 0 <= i < N, got {text!r}")
    return i, n


def shard_units(units: list[Unit], shard: int, num_shards: int) -> list[Unit]:
    return units[shard::num_shards]


def task_metadata(circuit: CircuitFile, setup: Setup) -> dict:
    return {**circuit.metadata, **setup.metadata()}


def _budget(total: int | None, pieces: int, count: int) -> int | None:
    """Budget for ``count`` of a pair's ``pieces`` pieces (rounded up)."""
    if total is None:
        return None
    if count == pieces:
        return total
    return count * math.ceil(total / pieces)


def build_tasks(cfg: Config, units: list[Unit]) -> list[sinter.Task]:
    groups = Counter((u.circuit, u.setup) for u in units)
    tasks = []
    for (circuit, setup), count in groups.items():
        if setup is None:  # paired: one task runs every setup
            decoder, meta = PAIRED_DECODER, {**circuit.metadata, PAIRED_KEY: cfg.paired_id}
        else:
            decoder, meta = setup.name, task_metadata(circuit, setup)
        tasks.append(sinter.Task(
            circuit_path=circuit.path,
            decoder=decoder,
            json_metadata=meta,
            collection_options=sinter.CollectionOptions(
                max_shots=_budget(cfg.max_shots, cfg.pieces, count),
                max_errors=_budget(cfg.max_errors, cfg.pieces, count),
            ),
        ))
    return tasks


def samplers(cfg: Config) -> dict[str, sinter.Sampler]:
    if cfg.paired:
        return {PAIRED_DECODER: PairedSampler(
            [(s.name, s.setup_id, s.spec, s.ensemble) for s in cfg.setups],
            stop_rule=cfg.stop_rule,
            batch_seconds=cfg.batch_seconds,
            save_shots=cfg.save_shots,
            # Absolute, since sinter's workers write the files.
            shots_dir=str((cfg.run_dir / "shots").resolve()),
            paired_id=cfg.paired_id,
        )}
    return {s.name: SetupSampler(s.spec, s.ensemble) for s in cfg.setups}


def _csv_path(cfg: Config, shard: tuple[int, int] | None) -> Path:
    name = "local.csv" if shard is None else f"shard-{shard[0]:04d}-of-{shard[1]:04d}.csv"
    return cfg.run_dir / "sinter" / name


def run(cfg: Config, workers: int, shard: tuple[int, int] | None = None) -> Path:
    """Collect statistics for every unit (or one shard's units).  Returns the CSV path."""
    all_units = plan_units(cfg, select_circuits(cfg))
    units = all_units if shard is None else shard_units(all_units, *shard)
    out = _csv_path(cfg, shard)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Copy atomically: several shards may start at once.
    tmp = cfg.run_dir / f".config.toml.{os.getpid()}"
    shutil.copyfile(cfg.path, tmp)
    os.replace(tmp, cfg.run_dir / "config.toml")

    if not units:
        print(f"shard {shard[0]}/{shard[1]}: nothing to do "
              f"({len(all_units)} unit(s) spread over {shard[1]} shards)")
        return out

    tasks = build_tasks(cfg, units)
    print(f"{len(tasks)} task(s) from {len(units)} unit(s), {workers} worker(s) -> {out}")
    sinter.collect(
        num_workers=workers,
        tasks=tasks,
        custom_decoders=samplers(cfg),
        save_resume_filepath=out,
        print_progress=True,
        max_batch_size=cfg.max_batch_size,
        hint_num_tasks=len(tasks),
    )
    return out


# --------------------------------------------------------------------------- #
# Merging
# --------------------------------------------------------------------------- #
def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True)


def _ratio(num, den):
    return num / den if den else float("nan")


# Circuit metadata columns lead with these (when present), then the rest A-Z.
_LEAD_KEYS = ("code", "memory", "distance", "rounds", "error_rate", "noise_model", "circuit")


def _sort_key(meta: dict, setup_rank: int):
    def part(v):
        return (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v))
    return tuple(part(meta.get(k, "")) for k in _LEAD_KEYS) + (setup_rank,)


def _ordered(meta: dict) -> dict:
    lead = [k for k in _LEAD_KEYS if k in meta]
    return {k: meta[k] for k in lead + sorted(set(meta) - set(lead))}


def summary_rows(setup_list: list[Setup], stats: list[sinter.TaskStats]) -> list[dict]:
    """One readable row per (circuit, setup).  Every stat's decoder must be in ``setup_list``."""
    setups = {s.name: s for s in setup_list}
    rank = {s.name: i for i, s in enumerate(setup_list)}
    rows = []
    for st in stats:
        setup = setups[st.decoder]
        circuit_meta = _ordered({k: v for k, v in st.json_metadata.items() if k not in SETUP_KEYS})
        ens = setup.ensemble or {}
        cc = st.custom_counts
        row = {
            **circuit_meta,
            "setup": setup.name,
            "backend": setup.spec["backend"],
            "ensemble_size": ens.get("size", ""),
            "perturb_size": ens.get("perturb_size", ""),
            "perturb_dist": dist_label(ens.get("dist")) if ens else "",
            "shots": st.shots,
            "errors": st.errors,
            "logical_error_rate": _ratio(st.errors, st.shots),
            "converged_rate": _ratio(cc["converged"], st.shots),
            "valid_rate": _ratio(cc["valid"], st.shots),
            "mean_iterations": _ratio(cc["iterations"], st.shots),
            "mean_member_iterations": _ratio(cc["member_iterations"], st.shots) if ens else "",
            "mean_member_iterations_max": _ratio(cc["member_iterations_max"], st.shots) if ens else "",
            "seconds": st.seconds,
            "seconds_per_shot": _ratio(st.seconds, st.shots),
            "setup_id": setup.setup_id,
            "decoder_params": _canonical(setup.spec),
        }
        rows.append((_sort_key(circuit_meta, rank[setup.name]), row))
    return [row for _, row in sorted(rows, key=lambda t: t[0])]


def _write_rows(rows: list[dict], path: Path) -> None:
    fields: list[str] = []
    for r in rows:
        fields.extend(k for k in r if k not in fields)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _merge_paired(cfg: Config, sinter_stats: list[sinter.TaskStats]) -> list[sinter.TaskStats]:
    """Per-setup stats rebuilt from the per-shot files, plus per_shot/ and paired.csv.

    The files are the ground truth.  After an interrupted run they can hold more
    shots than sinter's CSV (never fewer), because a batch is written before
    sinter records it; that difference is reported, not corrected.
    """
    groups, ignored = load_batches(cfg.run_dir / "shots", cfg.paired_id)
    if ignored:
        print(f"ignoring {ignored} batch file(s) written with different setups or stop rule")
    if not groups:
        raise FileNotFoundError(
            f"no per-shot files under {cfg.run_dir / 'shots'} match the current config; run first")

    on_disk = sum(len(g["arrays"]["s0_iterations"]) for g in groups.values())
    in_csv = sum(st.shots for st in sinter_stats
                 if st.decoder == PAIRED_DECODER and st.json_metadata.get(PAIRED_KEY) == cfg.paired_id)
    if on_disk > in_csv:
        print(f"per-shot files hold {on_disk - in_csv} more shot(s) than sinter recorded "
              f"({on_disk} vs {in_csv}) -- expected after an interrupted run; totals use the files")
    elif on_disk < in_csv:
        print(f"WARNING: sinter recorded {in_csv} shots but the per-shot files hold only {on_disk}; "
              f"batch files may be missing from {cfg.run_dir / 'shots'}")

    write_per_shot(groups, cfg.run_dir / "per_shot")
    written = ["per_shot/"]
    for name, make in (("paired.csv", paired_rows), ("sub_ensembles.csv", sub_ensemble_rows)):
        rows = [{**_ordered(meta), **row} for meta, row in make(cfg.setups, groups)]
        if rows:
            _write_rows(rows, cfg.run_dir / name)
            written.append(name)
    batches = sum(g["batches"] for g in groups.values())
    print(f"{batches} batch file(s), {on_disk} shot(s) -> {', '.join(written)}")
    return shot_taskstats(cfg.setups, cfg.paired_id, groups)


def merge(cfg: Config) -> tuple[Path, Path]:
    """Combine every shard's results into ``stats.csv`` (sinter format) and ``summary.csv``.

    Unpaired: rows whose setup no longer matches the config -- e.g. from before a
    decoder parameter was changed -- are left out, and counted in the printout.
    Paired: totals are rebuilt from the per-shot files; see ``_merge_paired``.
    """
    files = sorted((cfg.run_dir / "sinter").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no shard CSVs under {cfg.run_dir / 'sinter'}; run first")
    stats = sinter.read_stats_from_csv_files(*files)

    if cfg.paired:
        kept = _merge_paired(cfg, stats)
    else:
        current = {(s.name, s.setup_id) for s in cfg.setups}
        kept = [
            st for st in stats
            if (st.decoder, st.json_metadata.get("setup_id")) in current
        ]
        if len(kept) < len(stats):
            print(f"ignoring {len(stats) - len(kept)} row(s) from setups not in the current config")

    stats_path, summary_path = write_stats_and_summary(cfg.run_dir, cfg.setups, kept)
    print(f"merged {len(files)} file(s): {len(kept)} row(s) -> {stats_path}, {summary_path}")
    return stats_path, summary_path


def write_stats_and_summary(run_dir: Path, setup_list: list[Setup],
                            stats: list[sinter.TaskStats]) -> tuple[Path, Path]:
    """``stats.csv`` in sinter's format and the readable ``summary.csv``."""
    stats_path = run_dir / "stats.csv"
    with open(stats_path, "w") as f:
        print(sinter.CSV_HEADER, file=f)
        for st in stats:
            print(st.to_csv_line(), file=f)
    summary_path = run_dir / "summary.csv"
    _write_rows(summary_rows(setup_list, stats), summary_path)
    return stats_path, summary_path


def describe_plan(cfg: Config, num_shards: int | None = None) -> str:
    """Human-readable overview of what a run would do."""
    circuits = select_circuits(cfg)
    units = plan_units(cfg, circuits)
    groups: dict[tuple, list] = {}
    for c in circuits:
        key = (c.metadata.get("code", c.metadata.get("circuit")), c.metadata.get("memory", ""))
        groups.setdefault(key, []).append(c.metadata.get("error_rate"))
    lines = [f"experiment {cfg.name!r} -> {cfg.run_dir}", f"{len(circuits)} circuit(s):"]
    for (code, memory), rates in groups.items():
        known = sorted(r for r in rates if isinstance(r, (int, float)))
        span = f", p in [{known[0]:g}, {known[-1]:g}]" if known else ""
        lines.append(f"  {code} {memory}: {len(rates)} circuit(s){span}")
    lines.append(f"{len(cfg.setups)} setup(s):")
    for s in cfg.setups:
        ens = (f" + ensemble(size={s.ensemble['size']}, perturb={s.ensemble['perturb_size']:g} "
               f"x {dist_label(s.ensemble.get('dist'))})" if s.ensemble else "")
        lines.append(f"  {s.name}: {s.decoder} [{s.spec['backend']}]{ens}")
    budget = f"max_shots={cfg.max_shots}" + (f", max_errors={cfg.max_errors}" if cfg.max_errors else "")
    if cfg.paired:
        lines.append(f"paired: every setup decodes every shot; stop_rule={cfg.stop_rule!r}, "
                     f"batches of ~{cfg.batch_seconds:g} s, save_shots={cfg.save_shots}")
        lines.append(f"{len(units)} unit(s) = circuits x {cfg.pieces} piece(s); per circuit: {budget}")
    else:
        lines.append(f"{len(units)} unit(s) = circuits x setups x {cfg.pieces} piece(s); per pair: {budget}")
    if num_shards:
        sizes = [len(shard_units(units, i, num_shards)) for i in range(num_shards)]
        lines.append(f"{num_shards} shard(s): {min(sizes)}-{max(sizes)} unit(s) each")
        if num_shards > len(units):
            lines.append(f"  note: only {len(units)} shard(s) would have work")
    return "\n".join(lines)
