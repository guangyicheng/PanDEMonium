"""Command-line interface: ``python -m perturbation_bp <command> ...``.

    manifest DIR [--stats]      write DIR/manifest.json describing every circuit
    plan CONFIG [--shards N]    show circuits, setups and work units; run nothing
    run CONFIG [--workers N] [--shard i/N]
                                collect statistics (all units, or one shard);
                                without --shard the results are merged at the end
    merge CONFIG                combine shard CSVs into stats.csv + summary.csv

    replay CONFIG [--workers N] [--shard i/N] [--plan [--shards N]]
                                decode saved shots with new setups (see replay.py);
                                without --shard the results are merged at the end
    replay-merge CONFIG         combine replay chunks with the source's results
"""

from __future__ import annotations

import argparse
import os

from .circuits import write_manifest
from .config import load_config
from .run import describe_plan, merge, parse_shard, run


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m perturbation_bp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    default_workers = max(1, (os.cpu_count() or 2) - 1)

    p = sub.add_parser("manifest", help="write a manifest.json for a circuit folder")
    p.add_argument("folder")
    p.add_argument("--out", help="manifest path (default: FOLDER/manifest.json)")
    p.add_argument("--stats", action="store_true",
                   help="also record detector/observable/mechanism counts (builds every DEM)")

    p = sub.add_parser("plan", help="show what a config would run")
    p.add_argument("config")
    p.add_argument("--shards", type=int, help="also show how units split over N shards")

    p = sub.add_parser("run", help="collect statistics")
    p.add_argument("config")
    p.add_argument("--workers", type=int, default=default_workers,
                   help="sinter worker processes (default: cpu count - 1)")
    p.add_argument("--shard", help="run only shard i of N, written i/N (0-based)")

    p = sub.add_parser("merge", help="combine shard results")
    p.add_argument("config")

    p = sub.add_parser("replay", help="decode saved shots with new setups")
    p.add_argument("config")
    p.add_argument("--workers", type=int, default=default_workers,
                   help="worker processes (default: cpu count - 1)")
    p.add_argument("--shard", help="decode only shard i of N, written i/N (0-based)")
    p.add_argument("--plan", action="store_true", help="show what would be decoded; decode nothing")
    p.add_argument("--shards", type=int, help="with --plan: show how chunks split over N shards")

    p = sub.add_parser("replay-merge", help="combine replay results with the source's")
    p.add_argument("config")

    args = parser.parse_args(argv)

    if args.command == "manifest":
        out = write_manifest(args.folder, out=args.out, with_stats=args.stats)
        print(f"wrote {out}")
    elif args.command == "plan":
        print(describe_plan(load_config(args.config), args.shards))
    elif args.command == "run":
        cfg = load_config(args.config)
        shard = parse_shard(args.shard) if args.shard else None
        run(cfg, workers=args.workers, shard=shard)
        if shard is None:
            merge(cfg)
        else:
            print(f"shard done; once every shard has finished: "
                  f"python -m perturbation_bp merge {args.config}")
    elif args.command == "merge":
        merge(load_config(args.config))
    elif args.command in ("replay", "replay-merge"):
        # Imported here: replay pulls in multiprocessing machinery the other
        # commands don't need.
        from .replay import describe_replay, load_replay_config, merge_replay, run_replay

        cfg = load_replay_config(args.config)
        if args.command == "replay-merge":
            merge_replay(cfg)
        elif args.plan:
            print(describe_replay(cfg, args.shards))
        else:
            shard = parse_shard(args.shard) if args.shard else None
            run_replay(cfg, workers=args.workers, shard=shard)
            if shard is None:
                merge_replay(cfg)
            else:
                print(f"shard done; once every shard has finished: "
                      f"python -m perturbation_bp replay-merge {args.config}")
