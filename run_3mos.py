#!/usr/bin/env python3
"""Run the optical/SAR benchmark with locally supplied data and baseline assets.

1. Obtain 3M-OS/3MOS at the revision in prepare_3mos.py. Extract the five
   sensor directories under benchmark/data, then run:
   python -B prepare_3mos.py --split-dir upstream/3MOS/data_split --data-root benchmark/data --output-root benchmark
2. Supply the external methods in benchmark/baselines/method_sources.json
   under models/, and HOPC under benchmark/baselines/hopc/.
3. Check the plan with --dry-run. Run --split test or --split all.
   Use --scalar-only for the seven scalar representations without third-party
   models. This mode does not create the full 19-configuration reports.
4. After the test split, run revision/paired_clock.py and revision/peak_check.py.
   Full reports also support revision/exclusions.py and external/threshold_3mos.py.
"""
from __future__ import annotations
import argparse
import importlib.metadata
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "benchmark"
SYSTEMS = ("HOPC_Py", "OfficialHOPC_MEX_ABI", "RIFT", "XFeat", "MINIMA_LoFTR")


def commands(args):
    py = [sys.executable, "-B"]
    baseline = py + [str(STAGE/"baselines/run_baselines.py")]
    systems = ["--systems", *args.systems]
    preflight = baseline + systems + ["--preflight", "--out", str(STAGE/"baselines/checks/interfaces.sqlite")]
    jobs = [] if args.scalar_only else [preflight]
    if args.preflight:
        return jobs
    splits = ("test", "val", "train") if args.split == "all" else (args.split,)
    for split in splits:
        scalar = STAGE / f"engine/results/scalar_{split}.sqlite"
        baselines = STAGE / f"baselines/results/baselines_{split}.sqlite"
        jobs.append(py + [str(STAGE/"engine/scalar_runner.py"),
            "--manifest", str(args.manifest), "--data-root", str(args.data_root),
            "--out", str(scalar), "--split", split, "--group", "all", "--workers", str(args.workers)])
        if args.scalar_only:
            continue
        jobs.append(baseline + systems + ["--manifest", str(args.manifest),
            "--data-root", str(args.data_root), "--out", str(baselines),
            "--split", split, "--workers", str(min(args.workers, 2))])
        report = STAGE / f"analysis/reports/{split}"
        jobs.append(py + [str(STAGE/"analysis/aggregate_3mos.py"),
            "--manifest", str(args.manifest), "--sqlite", str(scalar), str(baselines),
            "--split", split, "--output", str(report), "--bootstrap-reps", "2000"])
    return jobs


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest",type=Path,default=STAGE/"metadata/pairs.jsonl")
    p.add_argument("--data-root",type=Path,default=STAGE/"data")
    p.add_argument("--scalar-only",action="store_true",help="Skip descriptors, learned methods and full aggregation")
    p.add_argument("--split",choices=("test","val","train","all"),default="test")
    p.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    p.add_argument("--systems",nargs="+",choices=SYSTEMS,default=list(SYSTEMS),
                   help="Default all five; subsets produce incomplete benchmark coverage")
    p.add_argument("--dry-run",action="store_true",help="Print commands only; no data, dependencies, or writes required")
    p.add_argument("--preflight",action="store_true",help="Probe scalar packages and selected baseline interfaces; no dataset evaluation")
    a=p.parse_args(argv)
    if a.scalar_only and (a.preflight or a.systems != list(SYSTEMS)):
        p.error("--scalar-only does not take --preflight or a baseline subset")
    if len(a.systems)!=len(set(a.systems)):
        p.error("duplicate systems")
    a.manifest=a.manifest.resolve(); a.data_root=a.data_root.resolve()
    if not a.dry_run:
        if sys.version_info < (3,10):
            p.error("Python >=3.10 is required; Python 3.10 is the reference environment")
        for name in ("numpy","scipy","numba","opencv-python","PyWavelets","tifffile","Pillow","phasepack"):
            try: print(name,importlib.metadata.version(name),flush=True)
            except importlib.metadata.PackageNotFoundError: p.error("Missing dependency: "+name+"; install requirements.txt")
        if not a.preflight and (not a.manifest.is_file() or not a.data_root.is_dir()):
            p.error("Missing input. Run prepare_3mos.py first; see --help for the expected data layout.")
        if not a.preflight and not a.scalar_only:
            splits=("test","val","train") if a.split=="all" else (a.split,)
            for split in splits:
                report=STAGE/f"analysis/reports/{split}"
                if report.exists() and any(report.iterdir()):
                    p.error("Report directory must be new or empty: "+str(report)+"; move it before resuming")
    if set(a.systems)!=set(SYSTEMS):
        print("Subset selected: regenerated reports cannot qualify as a complete benchmark.",flush=True)
    for cmd in commands(a):
        print(subprocess.list2cmdline(cmd) if sys.platform=="win32" else shlex.join(cmd),flush=True)
        if not a.dry_run:
            result=subprocess.run(cmd,cwd=ROOT)
            if result.returncode:
                return result.returncode
    return 0


if __name__=="__main__":
    raise SystemExit(main())
