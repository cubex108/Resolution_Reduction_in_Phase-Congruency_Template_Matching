"""Serial frozen-crop timing; generated files are restricted to timing/."""
from __future__ import annotations
import os
import sys
sys.dont_write_bytecode = True
THREAD_ENV = {k: "1" for k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_THREAD_LIMIT")}
THREAD_ENV.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
os.environ.update(THREAD_ENV)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# No numerical imports before thread limits/cache paths have been configured.
import argparse
import ast
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform
import random
import time
import traceback

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
METHODS = ("full_pc", "down_pc", "mfpc")
LABELS = {"full_pc": "Full PC", "down_pc": "Downsample + PC", "mfpc": "MFPC"}
DATASETS = ("external_pilot_osdataset_corrected", "external_pilot_3mos_corrected")
SOURCE_NAMES = ("benchmark/engine/runtime/imaging_core.py", "benchmark/engine/runtime/matching_metrics.py", "pilots/run_external_pilot_corrected.py")
STAGES = ("feature_s", "matching_joint_mi_ccre_s", "peak_decode_joint_s", "end_to_end_s")
LOCATION_FIELDS = (
    "source", "sensor", "scene", "true_yx", "estimated_yx", "error_px", "success3", "valid", "status",
    "peak_ties", "near_peak_candidates", "spatially_ambiguous_peak", "success3_unambiguous", "PSR",
    "template_occupied_bins", "template_entropy_nats")
FLOAT_FIELDS = {"error_px", "PSR", "template_entropy_nats"}
NOTICE = ("One selected offset only; default (dy,dx)=(10,10). No claim about other offsets. "
          "Repeated trials within a pair are not independent scenes. MI and CCRE are computed jointly: "
          "one matching cost. No legacy diagnostic or FFT-descriptor runtime is speed evidence.")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, records):
    if not records:
        Path(path).write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(k for row in records for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def inside(path):
    result = Path(path).resolve()
    if not result.is_relative_to(HOME) or result == HOME:
        raise ValueError(f"Output must be a subdirectory of {HOME}: {result}")
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--test-only", action="store_true", help="TEST_ONLY: exactly one pair, one template, warmup=1/reps=1")
    mode.add_argument("--run-benchmark", action="store_true", help="Explicitly request a timing run")
    p.add_argument("--list-pairs", action="store_true", help="List frozen IDs; no numerical imports or output writes")
    p.add_argument("--pair-id", action="append", help="Repeat to select IDs; otherwise all frozen 24")
    p.add_argument("--template-size", type=int, nargs="+", choices=(48, 128), default=[48, 128])
    p.add_argument("--offset", type=int, nargs=2, metavar=("DY", "DX"), default=[10, 10], help="ONE frozen offset per invocation")
    p.add_argument("--warmup", type=int, default=3, help="Discarded trials per pair/template/method, beyond mandatory bootstrap")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261030)
    p.add_argument("--output", type=Path, help="New/empty output directory restricted to timing/")
    a = p.parse_args()
    if not a.list_pairs and not (a.test_only or a.run_benchmark):
        p.error("Choose --test-only or explicitly --run-benchmark; no run starts implicitly")
    if a.warmup < 0 or a.repetitions < 1:
        p.error("warmup >= 0 and repetitions >= 1 required")
    if len(set(a.template_size)) != len(a.template_size) or (a.pair_id and len(set(a.pair_id)) != len(a.pair_id)):
        p.error("Duplicate templates or pair IDs")
    if a.test_only and (not a.pair_id or len(a.pair_id) != 1 or len(a.template_size) != 1):
        p.error("TEST_ONLY requires one --pair-id and one --template-size")
    if a.test_only and (a.warmup != 1 or a.repetitions != 1):
        p.error("TEST_ONLY requires --warmup 1 --repetitions 1")
    return a


def load_frozen(args):
    protocols, entries, inputs = [], [], {}
    source_hashes = {name: sha(ROOT / name) for name in SOURCE_NAMES}
    for dataset in DATASETS:
        directory = ROOT / "results" / dataset
        path = directory / "protocol.json"
        protocol = read_json(path)
        unsigned = {k: v for k, v in protocol.items() if k != "signature"}
        if canonical(unsigned) != protocol["signature"]:
            raise ValueError(f"Invalid frozen protocol signature: {path}")
        for name, value in source_hashes.items():
            if protocol["code_hashes"][name] != value:
                raise ValueError(f"Frozen source changed: {name}")
        expected = {"template_sizes": [48, 128], "grid_step": 2, "grid_count": 3249, "bins": 32}
        if any(protocol[k] != v for k, v in expected.items()) or len(protocol["pairs"]) != 12:
            raise ValueError(f"Unexpected frozen protocol geometry/count: {path}")
        if args.offset not in protocol["offsets"]:
            raise ValueError(f"Offset {args.offset} has no frozen reference in {path}")
        inputs[str(path)] = sha(path)
        observation_path = directory / "observations.json"
        observations = read_json(observation_path)
        inputs[str(observation_path)] = sha(observation_path)
        index = {}
        for rec in observations:
            key = (rec["pair_id"], rec["template_size"], tuple(rec["offset"]), rec["system"], rec["measure"])
            if key in index:
                raise ValueError(f"Duplicate frozen localization: {key}")
            index[key] = rec
        for pair in protocol["pairs"]:
            crop_path = directory / "crops" / (pair["pair_id"] + ".npz")
            crop_hash = sha(crop_path)
            if crop_hash != pair["crop_sha256"]:
                raise ValueError(f"Changed frozen crop: {crop_path}")
            inputs[str(crop_path)] = crop_hash
            entries.append(dict(pair=pair, dataset=dataset, crop_path=crop_path, protocol=protocol,
                                old_index=index, observation_path=observation_path))
        protocols.append(dict(path=str(path), sha256=inputs[str(path)], signature=protocol["signature"],
                              PC_parameters=protocol["PC_parameters"], frozen_pairs=protocol["pairs"],
                              code_hashes=protocol["code_hashes"]))
    ids = [e["pair"]["pair_id"] for e in entries]
    if len(set(ids)) != 24:
        raise ValueError("Expected 24 unique pair IDs")
    if args.pair_id and set(args.pair_id) - set(ids):
        raise ValueError(f"Unknown pair IDs: {set(args.pair_id) - set(ids)}")
    return protocols, entries, inputs, source_hashes


def load_numeric(out):
    os.environ["NUMBA_CACHE_DIR"] = str(out / "numba_cache")
    os.environ["TMP"] = os.environ["TEMP"] = str(out / "tmp")
    (out / "tmp").mkdir()
    if (HOME / "_deps").exists():
        sys.path.insert(0, str(HOME / "_deps"))
    sys.path.insert(0, str(ROOT / "benchmark/engine/runtime"))
    global np, cv2, numba, imaging, metrics, threadpool_info, threadpool_limits
    import numpy as np
    import cv2
    import numba
    import imaging_core as imaging
    import matching_metrics as metrics
    from threadpoolctl import threadpool_info, threadpool_limits
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    numba.set_num_threads(1)
    if not metrics.NUMBA_AVAILABLE:
        raise RuntimeError("Numba required; pure Python fallback forbidden")
    try:
        import pyfftw
        pyfftw.config.NUM_THREADS = 1
    except ImportError:
        pass
    # The legacy runner has top-level mkdir/import side effects. Load only these
    # unmodified pure function ASTs, not the module or its historical time fields.
    source = ROOT / "pilots/run_external_pilot_corrected.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("base", "extract_result")]
    if {n.name for n in nodes} != {"base", "extract_result"}:
        raise ValueError("Missing frozen localization functions")
    context = {"np": np, "summarize_map": metrics.summarize_map}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), context)
    return context["base"], context["extract_result"]


def geometry(size, offset):
    search = size + 112
    ss = (256 - search) // 2
    tr, tc = ((256 - size) // 2 + v for v in offset)
    if not (0 <= tr <= 256 - size and 0 <= tc <= 256 - size):
        raise ValueError("Template outside frozen crop")
    return dict(template_size=size, template_origin_yx=[tr, tc], search_origin_yx=[ss, ss],
                search_shape=[search, search], true_yx=[tr - ss, tc - ss],
                candidate_shape=[57, 57], candidate_count=3249, step=2, bins=32)


def feature_pair(a, b, method):
    return imaging.extract_feature(a, method), imaging.extract_feature(b, method)


def joint_maps(features, geom):
    aa, bb = features
    tr, tc = geom["template_origin_yx"]
    ss = geom["search_origin_yx"][0]
    size, search = geom["template_size"], geom["search_shape"][0]
    return metrics.similarity_maps(aa[tr:tr + size, tc:tc + size], bb[ss:ss + search, ss:ss + search],
                                   bins=32, step=2, template_range=(0, 1), search_range=(0, 1))


def decode_joint_peaks(scores):
    """Decode both maps without reading reference positions or calculating error."""
    decoded = {}
    for measure in ("MI", "CCRE"):
        score = scores[measure]
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite scalar score map")
        i, j = np.unravel_index(np.argmax(score), score.shape)
        peak, low = float(score[i,j]), float(score.min())
        valid = peak-low > max(abs(peak),abs(low),1e-300)*1e-12
        decoded[measure] = dict(valid=valid, estimated_yx=[float(scores["rows"][i]),float(scores["cols"][j])] if valid else None)
    return decoded


def trial(a, b, method, geom, profile_order):
    """Two fresh pipelines, including decoding; scoring against truth stays outside clocks."""
    result = {"decoded": {}}
    for profile in profile_order:
        if profile == "split":
            begin = time.perf_counter_ns()
            features = feature_pair(a, b, method)
            feature_stop = time.perf_counter_ns()
            scores = joint_maps(features, geom)
            matching_stop = time.perf_counter_ns()
            decoded = decode_joint_peaks(scores)
            decoding_stop = time.perf_counter_ns()
            result["feature_s"] = (feature_stop-begin)*1e-9
            result["matching_joint_mi_ccre_s"] = (matching_stop-feature_stop)*1e-9
            result["peak_decode_joint_s"] = (decoding_stop-matching_stop)*1e-9
            result["split_sum_s"] = (decoding_stop-begin)*1e-9
        else:
            begin = time.perf_counter_ns()
            features = feature_pair(a,b,method)
            scores = joint_maps(features,geom)
            decoded = decode_joint_peaks(scores)
            end = time.perf_counter_ns()
            result["end_to_end_s"] = (end-begin)*1e-9
        result[profile] = (features,scores)
        result["decoded"][profile] = decoded
    return result


def check_threads():
    info = threadpool_info()
    if any(pool["num_threads"] != 1 for pool in info):
        raise RuntimeError(f"Numerical pool is not single threaded: {info}")
    if cv2.getNumThreads() != 1 or numba.get_num_threads() != 1:
        raise RuntimeError("OpenCV/Numba thread limit failed")
    return dict(threadpools=info, opencv_threads=cv2.getNumThreads(), numba_threads=numba.get_num_threads(),
                opencv_opencl=cv2.ocl.useOpenCL(), environment={k: os.environ[k] for k in THREAD_ENV})


def localization(entry, method, features, scores, geom, base, extract_result, offset):
    if any(scores[m].shape != (57, 57) or not np.isfinite(scores[m]).all() for m in ("MI", "CCRE")):
        raise ValueError("Invalid map shape/values")
    axis = np.arange(0, 113, 2)
    if not np.array_equal(scores["rows"], axis) or not np.array_equal(scores["cols"], axis):
        raise ValueError("Unexpected candidate coordinates")
    tr, tc = geom["template_origin_yx"]
    size = geom["template_size"]
    q = metrics.quantize_fixed(features[0][tr:tr + size, tc:tc + size], 32, (0, 1))
    counts = np.bincount(q.ravel(), minlength=32)
    probs = counts[counts > 0] / q.size
    records = []
    for measure in ("MI", "CCRE"):
        rec = base(entry["pair"], size, offset, method, measure)
        rec.update(extract_result(scores[measure], scores["rows"], scores["cols"], np.array(geom["true_yx"]), size))
        rec.update(template_occupied_bins=int(len(probs)), template_entropy_nats=float(-np.sum(probs * np.log(probs))))
        records.append(rec)
    return records


def reconcile(entry, rec):
    key = (rec["pair_id"], rec["template_size"], tuple(rec["offset"]), rec["system"], rec["measure"])
    if key not in entry["old_index"]:
        raise ValueError(f"Missing frozen localization: {key}")
    old = entry["old_index"][key]
    differences = []
    for field in LOCATION_FIELDS:
        if field not in old:
            raise ValueError(f"Missing frozen field: {field}")
        left, right = rec[field], old[field]
        equal = bool(np.isclose(left, right, rtol=1e-9, atol=1e-10)) if field in FLOAT_FIELDS and left is not None and right is not None else left == right
        if not equal:
            differences.append(dict(field=field, current=left, frozen=right))
    return dict(current=rec, frozen={k: old[k] for k in LOCATION_FIELDS},
                reference_file=str(entry["observation_path"]), matched=not differences, differences=differences)


def statistics(values):
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), mean_s=float(x.mean()), median_s=float(np.median(x)),
                std_s=float(x.std(ddof=1)) if len(x) > 1 else None, min_s=float(x.min()), max_s=float(x.max()),
                p25_s=float(np.quantile(x, .25)), p75_s=float(np.quantile(x, .75)), p95_s=float(np.quantile(x, .95)))


def summaries(trials, mode, offset):
    grouped = defaultdict(list)
    for rec in trials:
        for stage in STAGES:
            grouped[(rec["pair_id"], rec["dataset"], rec["source"], rec["template_size"], rec["system"], stage)].append(rec[stage])
    pairs = []
    for (pair, dataset, source, size, method, stage), values in grouped.items():
        pairs.append(dict(mode=mode, pair_id=pair, dataset=dataset, source=source, template_size=size,
                          offset=offset, system=method, stage=stage, **statistics(values)))
    groups = defaultdict(list)
    for rec in pairs:
        for source in (rec["source"], "ALL"):
            groups[(source, rec["template_size"], rec["system"], rec["stage"])].append(rec)
    summary = []
    for (source, size, method, stage), rows in groups.items():
        summary.append(dict(mode=mode, source=source, template_size=size, offset=offset, system=method, stage=stage,
                            aggregation="across_pair_medians", n_pairs=len(rows), repetitions_per_pair=sorted({r["n"] for r in rows}),
                            **statistics([r["median_s"] for r in rows])))
    return pairs, summary


def runtime_sources():
    from phasepack import phasecong, tools
    import scipy
    import pywt
    import tifffile
    import threadpoolctl
    modules = [np, cv2, numba, imaging, metrics, scipy, pywt, tifffile, threadpoolctl, tools, inspect.getmodule(phasecong)]
    sources = {}
    for module in modules:
        path = Path(module.__file__).resolve()
        sources[module.__name__] = dict(path=str(path), sha256=sha(path))
    return sources, tools.fft2.__module__


def execute(args, out, meta):
    protocols, entries, input_hashes, source_hashes = load_frozen(args)
    base, extract_result = load_numeric(out)
    for protocol in protocols:
        if protocol["PC_parameters"] != imaging.PC_DEFAULTS:
            raise ValueError("PC parameters differ from frozen protocol")
    selected = [e for e in entries if not args.pair_id or e["pair"]["pair_id"] in args.pair_id]
    # All NPZ arrays loaded unchanged before timing. No rendering, resizing, normalization or translation.
    for entry in entries:
        with np.load(entry["crop_path"], allow_pickle=False) as arrays:
            a, b = arrays["a"], arrays["b"]
        for array in (a, b):
            if array.shape != (256, 256) or array.dtype != np.float32:
                raise ValueError("Expected original float32 256x256 crop")
            if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError("Invalid frozen sample values")
            array.setflags(write=False)
        entry["arrays"] = (a, b)
        entry["array_hashes"] = {side: array_sha(array) for side, array in zip(("a", "b"), (a, b))}
    rng = random.Random(args.seed)
    selected = selected.copy()
    rng.shuffle(selected)
    units = [(entry, size) for entry in selected for size in args.template_size]
    rng.shuffle(units)
    mode = "TEST_ONLY" if args.test_only else "BENCHMARK"
    meta.update(interpretation=NOTICE, source_hashes=source_hashes, protocols=protocols, frozen_input_hashes=input_hashes,
                frozen_array_inventory=[dict(pair_id=e["pair"]["pair_id"], dataset=e["dataset"], crop_path=str(e["crop_path"]),
                                             dtype="float32", shape=[256, 256], array_hashes=e["array_hashes"]) for e in entries],
                selected_pair_ids=[e["pair"]["pair_id"] for e in selected], n_pairs=len(selected),
                template_sizes=args.template_size, offset_dy_dx=args.offset,
                offset_scope="Only this single offset, not all six frozen offsets",
                feature_scope="Both complete 256x256 arrays freshly extracted per profile/trial/template",
                matching_scope="Template/search slicing + validation + fixed quantization + joint MI/CCRE maps",
                end_to_end_scope="Fresh two-image extraction, joint MI/CCRE maps, then truth-free peak decoding for both maps",
                peak_decode_scope="Both scalar-map peaks and flat-map validity; excludes error/PSR/entropy evaluation",
                excluded="Imports, NPZ/file I/O, JIT/cache initialization, warmups, hashing, truth-based error/PSR/entropy evaluation, reconciliation, serialization",
                split_sum_is_not_end_to_end_measurement=True,
                trial_profiles="split and end_to_end each run a fresh pipeline; profile/method order randomized",
                repetition_unit="Repeated measurements within pair/template; not independent scenes",
                warmup=args.warmup, repetitions=args.repetitions, random_seed=args.seed,
                stats="Descriptive: pair median first, aggregate pair medians; no speed claims or inferential testing",
                clock=dict(name="perf_counter_ns", **vars(time.get_clock_info("perf_counter"))))
    all_trials, comparisons, schedule, measurements = [], [], [], []
    bootstrap_start = time.perf_counter()
    # Initialize lazy FFT DLLs, then discover/limit their numerical thread pools.
    first = selected[0]["arrays"]
    for method in METHODS:
        feature_pair(*first, method)
    metrics.similarity_maps(first[0][:4, :4], first[1][:8, :8], bins=32, step=2, template_range=(0, 1), search_range=(0, 1))
    if not metrics._maps_quantized.nopython_signatures:
        raise RuntimeError("Histogram kernel did not compile in nopython mode")
    meta["bootstrap_wall_s_excluded"] = time.perf_counter() - bootstrap_start
    meta["bootstrap"] = "one full-size feature pair/method + tiny joint map; excluded even when warmup=0"
    sources, backend = runtime_sources()
    versions = {}
    for name in ("numpy", "scipy", "opencv-python", "opencv-python-headless", "numba", "llvmlite", "phasepack", "PyWavelets", "tifffile", "threadpoolctl"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    meta.update(runtime_source_hashes=sources, phasepack_fft_backend=backend, versions=versions,
                numba_signatures_before=[str(s) for s in metrics._maps_quantized.signatures])
    with threadpool_limits(limits=1):
        meta["threads_before"] = check_threads()
        save_json(out / "execution_metadata.json", meta)
        with (out / "raw_trials.jsonl").open("w", encoding="utf-8", newline="\n") as raw:
            for block_index, (entry, size) in enumerate(units):
                pair, (a, b) = entry["pair"], entry["arrays"]
                geom = geometry(size, args.offset)
                print(f"{mode} block {block_index + 1}/{len(units)} {pair['pair_id']} T={size} offset={args.offset}", flush=True)
                for phase, count in (("warmup", args.warmup), ("measured", args.repetitions)):
                    for repetition in range(1, count + 1):
                        methods = list(METHODS)
                        rng.shuffle(methods)
                        for rank, method in enumerate(methods, 1):
                            profiles = ["split", "end_to_end"]
                            rng.shuffle(profiles)
                            check_threads()
                            event = dict(sequence=len(schedule), mode=mode, block_index=block_index, pair_id=pair["pair_id"],
                                         template_size=size, offset=args.offset, phase=phase, repetition=repetition,
                                         method_order=methods.copy(), method_rank=rank, system=method, profile_order=profiles.copy())
                            result = trial(a, b, method, geom, profiles)
                            schedule.append(event)
                            if phase == "warmup":
                                continue
                            trial_id = f"{pair['pair_id']}:T{size}:{method}:R{repetition}"
                            rec = dict(**event, trial_id=trial_id, dataset=entry["dataset"], source=pair.get("source", "unknown"),
                                       sensor=pair.get("sensor", "unknown"), scene=pair.get("scene", "unknown"), label=LABELS[method],
                                       geometry=geom, crop_sha256=pair["crop_sha256"], feature_s=result["feature_s"],
                                       matching_joint_mi_ccre_s=result["matching_joint_mi_ccre_s"], peak_decode_joint_s=result["peak_decode_joint_s"], end_to_end_s=result["end_to_end_s"],
                                       split_sum_s=result["split_sum_s"], feature_hashes={}, map_hashes={}, localization={})
                            for profile in profiles:
                                features, scores = result[profile]
                                rec["feature_hashes"][profile] = [array_sha(v) for v in features]
                                rec["map_hashes"][profile] = {m: array_sha(scores[m]) for m in ("MI", "CCRE")}
                                locations = localization(entry, method, features, scores, geom, base, extract_result, args.offset)
                                rec["localization"][profile] = locations
                                for loc in locations:
                                    decoded = result["decoded"][profile][loc["measure"]]
                                    if bool(decoded["valid"]) != bool(loc["valid"]) or decoded["estimated_yx"] != loc["estimated_yx"]:
                                        raise RuntimeError("Timed peak decoding differs from localization evaluation")
                                    comparisons.append(dict(mode=mode, trial_id=trial_id, profile=profile, **reconcile(entry, loc)))
                            rec["split_vs_end_to_end_identical"] = (rec["feature_hashes"]["split"] == rec["feature_hashes"]["end_to_end"] and
                                                                     rec["map_hashes"]["split"] == rec["map_hashes"]["end_to_end"])
                            all_trials.append(rec)
                            raw.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                            raw.flush()
                            for stage in STAGES:
                                measurements.append({k: rec[k] for k in ("mode", "trial_id", "dataset", "source", "sensor", "scene", "pair_id",
                                    "template_size", "offset", "system", "repetition", "sequence", "method_rank", "profile_order")} |
                                                    dict(stage=stage, seconds=rec[stage]))
                            print(f"  rep={repetition} {method}: feature={rec['feature_s']:.6f}s joint_match={rec['matching_joint_mi_ccre_s']:.6f}s end_to_end={rec['end_to_end_s']:.6f}s", flush=True)
                if any(array_sha(array) != entry["array_hashes"][side] for side, array in zip(("a", "b"), (a, b))):
                    raise RuntimeError("Input arrays changed in memory")
        meta["threads_after"] = check_threads()
    meta["input_hashes_unchanged"] = all(sha(path) == value for path, value in input_hashes.items())
    meta["source_hashes_unchanged"] = source_hashes == {name: sha(ROOT / name) for name in SOURCE_NAMES}
    meta["numba_signatures_after"] = [str(s) for s in metrics._maps_quantized.signatures]
    meta["jit_signatures_unchanged"] = meta["numba_signatures_before"] == meta["numba_signatures_after"]
    pairs, summary = summaries(all_trials, mode, args.offset)
    write_csv(out / "measurements.csv", measurements)
    write_csv(out / "pair_summary.csv", pairs)
    write_csv(out / "summary.csv", summary)
    write_jsonl(out / "execution_order.jsonl", schedule)
    write_jsonl(out / "localization_reconciliation.jsonl", comparisons)
    flattened = []
    for comp in comparisons:
        row = {k: comp[k] for k in ("mode", "trial_id", "profile", "reference_file", "matched", "differences")}
        row.update({k: comp["current"][k] for k in ("pair_id", "template_size", "offset", "system", "measure")})
        for field in LOCATION_FIELDS:
            row["current_" + field], row["frozen_" + field] = comp["current"][field], comp["frozen"][field]
        flattened.append(row)
    write_csv(out / "localization_reconciliation.csv", flattened)
    checks = dict(localization_records=len(comparisons), localization_mismatches=sum(not r["matched"] for r in comparisons),
                  trial_count=len(all_trials), expected_trial_count=len(units) * len(METHODS) * args.repetitions,
                  split_and_end_to_end_identical=all(r["split_vs_end_to_end_identical"] for r in all_trials),
                  inputs_unchanged=meta["input_hashes_unchanged"], source_unchanged=meta["source_hashes_unchanged"],
                  no_new_jit_signatures=meta["jit_signatures_unchanged"])
    checks["passed"] = (checks["localization_mismatches"] == 0 and checks["trial_count"] == checks["expected_trial_count"] and
                        all(checks[k] for k in ("split_and_end_to_end_identical", "inputs_unchanged", "source_unchanged", "no_new_jit_signatures")))
    save_json(out / "validation.json", dict(mode=mode, **checks))
    meta.update(status=f"{mode}_COMPLETE" if checks["passed"] else f"{mode}_CHECK_FAILED", validation=checks,
                ended_utc=datetime.now(timezone.utc).isoformat(), requested_scope_complete=checks["passed"])
    # Completion always refers to requested scope, never infer formal completion from a smoke.
    meta["formal_24_pair_experiment_complete"] = bool(not args.test_only and len(selected) == 24 and set(args.template_size) == {48, 128} and checks["passed"])
    save_json(out / "execution_metadata.json", meta)
    return 0 if checks["passed"] else 2


def main():
    args = parse_args()
    if args.list_pairs:
        _, entries, _, _ = load_frozen(args)
        for entry in entries:
            print(entry["dataset"], entry["pair"]["pair_id"])
        return 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    mode = "TEST_ONLY" if args.test_only else "BENCHMARK"
    out = inside(args.output or HOME / ("smoke" if args.test_only else "runs") / f"{mode}_{stamp}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Refuse to overwrite nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    meta = dict(status=f"{mode}_STARTED", mode=mode, formal_24_pair_experiment_complete=False,
                started_utc=datetime.now(timezone.utc).isoformat(), local_time=datetime.now().astimezone().isoformat(),
                command=[sys.executable, *sys.argv], arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                output_directory=str(out), working_directory=str(Path.cwd()), python=sys.version, executable=sys.executable,
                platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                processor_identifier=os.environ.get("PROCESSOR_IDENTIFIER"), logical_cpu_count=os.cpu_count(),
                pid=os.getpid(), serial_process=True, runner_sha256=sha(__file__))
    save_json(out / "execution_metadata.json", meta)
    try:
        code = execute(args, out, meta)
    except Exception:
        meta.update(status=f"{mode}_FAILED", requested_scope_complete=False, exception=traceback.format_exc(), ended_utc=datetime.now(timezone.utc).isoformat())
        save_json(out / "execution_metadata.json", meta)
        raise
    finally:
        meta["total_invocation_wall_s_including_setup_validation_io"] = time.perf_counter() - started
        save_json(out / "execution_metadata.json", meta)
        files = sorted(str(p.resolve()) for p in out.rglob("*") if p.is_file())
        files.append(str(out / "output_files.txt"))
        (out / "output_files.txt").write_text("\n".join(files) + "\n", encoding="utf-8")
    print(f"{mode} status={meta['status']} wall={meta['total_invocation_wall_s_including_setup_validation_io']:.3f}s output={out}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
