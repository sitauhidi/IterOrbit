#!/usr/bin/env python3
"""Builds analysis/data/: every input of analysis/analysis.py as a CSV, so the analysis never reads a log.

Needs the experiments' workspace (their logs and the sweeps' own CSVs), which is not part of this repository: by
default the folder that contains this IterOrbit checkout, or the folder named by $ITERORBIT_EXPERIMENTS. Parsing
only, no experiments are run:
    python analysis/build_data.py

Every absolute path in the data is written relative to the workspace (dataset-imsm/..., SOTA/..., ...).

Two kinds of input:
  COPIED   CSVs the sweeps' own parsers already wrote (imsm-analysis/csv, mccreesh-analysis/csv, SOTA/,
           results/, the instance selections), copied unchanged under a name that says what they hold.
  PARSED   sweeps the analyses used to read from their logs, parsed here into one CSV each:
           iterorbit_runs.csv           every IterOrbit run of the extra sweeps (no accelerations, the
                                        one-at-a-time acceleration ablation, the OrbitSI-filter variants,
                                        the 2026-10-17 re-sweep), one row per run, timers as logged
           orbitsi_published_runs.csv   the OrbitSI package's published configuration, end to end and
                                        filter only, one row per run with its stage timers
           glasgow_count.csv            the Glasgow solver's counting runs on the unlabelled benchmark
           glasgow_runs.csv             its enumeration runs (both benchmarks) and labelled counting runs
           graphql_runs.csv             GraphQL's counting, enumeration and filter-only runs
           pilos_runs.csv               Pilos's enumeration runs, each with its own index build
           pilos_mem.csv                Pilos's peak memory on the 38 instances of enum_mem_all8.csv
           index_build_logs.csv         the index-build and OrbitSI load-split measurements
           labelled_graphs.csv          size and labels of the eight labelled data graphs
           unlabelled_filter_no_orbit.csv  the unlabelled orbit-free fixpoint sweep's CSV, with the 47 pairs
                                        rerun after the round-1 stopping fix patched in

data/MANIFEST.csv lists every file with its source and row count.
"""
import csv
import glob
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ROOT = os.environ.get("ITERORBIT_EXPERIMENTS") or os.path.dirname(os.path.dirname(HERE))
WORKSPACE_DIRS = ("dataset-imsm", "dataset-mccreesh-graph", "imsm-analysis", "mccreesh-analysis", "SOTA", "IterOrbit", "OrbitSI")
ABSOLUTE = re.compile(r"(?:/[^/,\"\s]+)+?/(?=(?:%s)/)" % "|".join(WORKSPACE_DIRS))


def relative(text):
    """text with every absolute path into the workspace made relative to it."""
    return ABSOLUTE.sub("", text)


def write_csv(name, text):
    with open(os.path.join(DATA, name), "w") as f:
        f.write(relative(text))

COPIED = {
    "labelled_patterns.csv": "dataset-imsm/selected_profiling_patterns.csv",
    "unlabelled_pairs.csv": "dataset-mccreesh-graph/selected_profiling_pairs.csv",
    "labelled_filter_singlepass.csv": "imsm-analysis/csv/filter_efficacy_results.csv",
    "labelled_filter_fixpoint.csv": "imsm-analysis/csv/filter_efficacy_fixpoint_results.csv",
    "labelled_filter_fixpoint_rounds.csv": "imsm-analysis/csv/filter_efficacy_fixpoint_rounds.csv",
    "labelled_filter_no_orbit.csv": "imsm-analysis/csv/filter_efficacy_no_orbit_results.csv",
    "unlabelled_filter_singlepass.csv": "mccreesh-analysis/csv/filter_efficacy_results.csv",
    "unlabelled_filter_fixpoint.csv": "mccreesh-analysis/csv/filter_efficacy_fixpoint_results.csv",
    "unlabelled_filter_fixpoint_rounds.csv": "mccreesh-analysis/csv/filter_efficacy_fixpoint_rounds.csv",
    "labelled_iterorbit_e2e.csv": "SOTA/_orbitex_accelerated_sweep_results.csv",
    "labelled_sota_runs.csv": "SOTA/_sota_sweep_results.csv",
    "labelled_e2e_per_pattern.csv": "SOTA/_orbitex_vs_sota_per_pattern.csv",
    "unlabelled_e2e_phases.csv": "mccreesh-analysis/csv/e2e_phases.csv",
    "unlabelled_e2e_results.csv": "mccreesh-analysis/csv/e2e_results.csv",
    "unlabelled_glasgow_ground_truth.csv": "mccreesh-analysis/csv/glasgow_ground_truth.csv",
    "unlabelled_sota_filter_candidates.csv": "mccreesh-analysis/csv/sota_filter_candidates.csv",
    "unlabelled_induced_e2e.csv": "mccreesh-analysis/csv/induced_e2e.csv",
    "index_build_times.csv": "imsm-analysis/csv/index_build_times.csv",
    "enum_e2e.csv": "imsm-analysis/csv/enum_e2e.csv",
    "enum_mem.csv": "imsm-analysis/csv/enum_mem.csv",
    # the paper's memory sample: all eight systems on 38 instances (2026-12-19 resample)
    "enum_mem_all8.csv": "imsm-analysis/csv/enum_mem_all8.csv",
    # enumeration searching the input data graph instead of the contracted one (--search-full-graph), both arms
    # per instance, as parsed by the sweep's own parse.py
    "search_graph.csv": "results/search_full_graph_20261219/paired.csv",
    "accel_ablation.csv": "imsm-analysis/csv/accel_ablation.csv",
    "single_pass_e2e.csv": "imsm-analysis/csv/orbitsi_mode_e2e.csv",
    "accel_ablation_instances.csv": "imsm-analysis/logs/accel_ablation/instances.csv",
}

ITERORBIT_SWEEPS = [
    ("imsm", "no_accel", "imsm-analysis/logs/no_accel_e2e"),
    ("mccreesh", "no_accel", "mccreesh-analysis/logs/no_accel_e2e"),
    ("imsm", "accel_ablation", "imsm-analysis/logs/accel_ablation"),
    ("imsm", "orbitsi_filter", "imsm-analysis/logs/orbitsi_nosj_e2e"),
    ("imsm", "orbitsi_filter_nosym", "imsm-analysis/logs/orbitsi_nosj_nosym_e2e"),
    ("imsm", "resweep_20261017", "imsm-analysis/logs/iterorbit_e2e_20261017"),
    ("mccreesh", "resweep_20261017", "mccreesh-analysis/logs/iterorbit_e2e_20261017"),
    # the enumeration sweep's first IterOrbit runs, with the label index on (the paper's runs, rerun without it,
    # are in enum_e2e.csv)
    ("imsm", "enum_label_index", "imsm-analysis/logs/enum_e2e_20261018/iterorbit"),
    ("mccreesh", "enum_label_index", "mccreesh-analysis/logs/enum_e2e_20261018/iterorbit"),
]


def num(pattern, text, cast=float):
    m = re.search(pattern, text, re.M)
    return cast(m.group(1)) if m else None


def job_task(path):
    m = re.search(r"_(\d+)(?:_(\d+))?\.(?:out|err)$", path)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2)) if m.group(2) else None


def read(path):
    with open(path, errors="replace") as f:
        return f.read()


def iterorbit_run(path):
    t = read(path)
    err = path[:-4] + ".err"
    stderr = read(err) if os.path.exists(err) else ""
    job, task = job_task(path)
    cmd = re.search(r"^Command: (.*)$", t, re.M)
    flags = ""
    if cmd:
        toks = cmd.group(1).split()
        keep, skip = [], False
        for i, tok in enumerate(toks):
            if skip:
                skip = False
                continue
            if tok in ("--data", "--pattern"):
                skip = True
                continue
            if tok.startswith("--") and tok not in ("--kill-after=10s",):
                keep.append(tok)
                if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                    keep.append(toks[i + 1])
                    skip = True
        flags = " ".join(keep)
    sym = re.search(r"^Symmetry breaking: (\d+) levels, multiplier (\d+)( \(truncated\))?", t, re.M)
    return {
        "job": job, "task": task, "file": os.path.basename(path),
        "header_bench": num(r"^\s*Bench:\s+(\S+)", t, str),
        "dataset": num(r"^\s*Dataset:\s+(\S+)", t, str), "pattern_name": num(r"^\s*Pattern:\s+(\S+)", t, str),
        "pattern_path": num(r"^Command: .* --pattern (\S+)", t, str),
        "flags": flags,
        "status": num(r"^STATUS:? (\w+)", t, str) or "MISSING",
        "elapsed_ms": num(r"^ELAPSED_MS: (\d+)", t),
        "load_ms": num(r"Total loading time: ([\d.]+) ms", t),
        "filter_ms": num(r"Total filtering time: ([\d.]+) ms", t),
        "order_us": num(r"Total ordering time: ([\d.]+) us", t),
        "symmetry_ms": num(r"Total symmetry time: ([\d.]+) ms", t),
        "symmetry_levels": int(sym.group(1)) if sym else None,
        "symmetry_multiplier": sym.group(2) if sym else None,
        "symmetry_truncated": bool(sym and sym.group(3)),
        "search_ms": num(r"Total searching time: ([\d.]+) ms", t),
        "exec_ms": num(r"Total execution time: ([\d.]+) ms", t),
        "count": num(r"^Matches found: (\d+)", t, str),
        "saturated": "exceeds 64 bits" in stderr or "exceeds 64 bits" in t,
    }


def iterorbit_runs():
    rows = []
    for bench, sweep, d in ITERORBIT_SWEEPS:
        for p in sorted(glob.glob(os.path.join(ROOT, d, "*.out"))):
            r = iterorbit_run(p)
            if r["dataset"] is None:
                continue
            hb = r.pop("header_bench")
            rows.append({"bench": hb or bench, "sweep": sweep, **r})
    return pd.DataFrame(rows)


def orbitsi_published_runs():
    rows = []
    for bench in ("imsm", "mccreesh"):
        for sweep, sub, prefix, line in (("e2e", "orbitsi_published_e2e", "osi_pub_e2e", "STAGES"),
                                         ("filter", "orbitsi_published_filter", "osi_pub_filter", "FILTER")):
            for p in sorted(glob.glob(os.path.join(ROOT, f"{bench}-analysis", "logs", sub, f"{prefix}_*_[0-9]*.out"))):
                t = read(p)
                job, task = job_task(p)
                r = {"bench": bench, "sweep": sweep, "job": job, "task": task, "file": os.path.basename(p),
                     "dataset": num(r"^\s*Dataset:\s+(\S+)", t, str), "pattern_name": num(r"^\s*Pattern:\s+(\S+)", t, str),
                     "status": num(r"^STATUS:? (\w+)", t, str) or "MISSING",
                     "load_ms": num(r"^LOAD \S+ ([\d.]+) ms", t), "has_line": False}
                m = re.search(rf"^{line} .*$", t, re.M)
                if m:
                    r["has_line"] = True
                    r["line"] = m.group(0)
                    for k, v in re.findall(r"(\S+)=(\S+)", m.group(0)):
                        r[f"kv:{k}"] = v
                rows.append(r)
    return pd.DataFrame(rows)


GRAPHQL_LOGS = [  # (bench, sweep, log glob): GraphQL through SubgraphMatchingSurvey, as the other baselines
    ("imsm", "count", "imsm-analysis/logs/sota_profiling_array/sota_graphql_*_[0-9]*.out"),
    ("mccreesh", "count", "mccreesh-analysis/logs/sota/sota_graphql_*_[0-9]*.out"),
    ("imsm", "enum", "imsm-analysis/logs/enum_e2e_20261018/graphql/enum_graphql_*_[0-9]*.out"),
    ("mccreesh", "enum", "mccreesh-analysis/logs/enum_e2e_20261018/graphql/enum_graphql_*_[0-9]*.out"),
    # its filter alone (SubgraphMatchingSurvey-mccreesh-filteronly: final candidate counts, no search)
    ("imsm", "filter", "imsm-analysis/logs/sota_filter_only/sota_fo_graphql_*_[0-9]*.out"),
    ("mccreesh", "filter", "mccreesh-analysis/logs/sota_filter_only/sota_fo_graphql_*_[0-9]*.out"),
]


def graphql_runs():
    """GraphQL's runs (-filter GQL -order GQL -engine GQL): the framework's phase timers in ms; filter-only runs also
    the final candidates (avg per pattern vertex, 0 when refuted: some set empty). A run still in progress has no
    STATUS line and is recorded as MISSING."""
    rows = []
    for bench, sweep, pattern in GRAPHQL_LOGS:
        for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
            t = read(p)
            job, task = job_task(p)
            sec = lambda key: (lambda v: None if v is None else v * 1e3)(num(rf"^{key} time \(seconds\): ([\d.]+)", t))
            rows.append({"bench": bench, "sweep": sweep, "job": job, "task": task, "file": os.path.basename(p),
                         "dataset": num(r"^\s*Dataset:\s+(\S+)", t, str), "pattern_name": num(r"^\s*Pattern:\s+(\S+)", t, str),
                         "status": num(r"^\s*STATUS:? (\w+)", t, str) or "MISSING", "elapsed_ms": num(r"^\s*ELAPSED_MS: (\d+)", t),
                         "read_ms": sec("Load graphs"), "filter_ms": sec("Filter vertices"), "build_table_ms": sec("Build table"),
                         "order_ms": sec("Generate query plan"), "enumerate_ms": sec("Enumerate"),
                         "count": num(r"^#Embeddings: (\d+)", t, str)})
            m = re.search(r"^final_candidates_cnt:([\d,]*)", t, re.M)
            if m:
                c = [int(v) for v in m.group(1).split(",") if v]
                refuted = bool(c) and min(c) == 0
                rows[-1].update(n_query_vertices=len(c), refuted=refuted,
                                avg_candidates=0.0 if refuted else (sum(c) / len(c) if c else None))
    return pd.DataFrame(rows)


PILOS_LOGS = [  # (bench, log glob): Pilos (ICDE 2025), enumeration only, SOTA/_baseline_test_scripts/pilos_enum_array.sbatch
    ("imsm", "imsm-analysis/logs/enum_e2e_20261018/pilos/pilos_*_[0-9]*.out"),
    ("mccreesh", "mccreesh-analysis/logs/enum_e2e_20261018/pilos/pilos_*_[0-9]*.out"),
]


def pilos_runs():
    """Pilos's enumeration runs (-filter PL -alpha 100 -beta 0, up to 10^5 embeddings, one thread). Each run first built
    its own data graph's eigenvalue index (-filter EC): index_ms is that build's own timer (the eigenvalue computation,
    graph loading and writing the index left out), index_wall_ms the whole index process. Pilos prints only its
    preprocessing (filter, table build and order, after reading the graph and the index) and enumeration times, in
    seconds, recorded here in ms. Labelled pattern names get ".graph", as in enum_e2e.csv. A run still in progress has
    no STATUS line and is recorded as MISSING."""
    rows = []
    for bench, pattern in PILOS_LOGS:
        for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
            t = read(p)
            job, task = job_task(p)
            m = re.search(r"^Matches: (\d+) .*?Total time (\S+) enumeration time: (\S+) preprocessing time: (\S+) "
                          r"candidate_sum: (\d+)", t, re.M)
            name = num(r"^\s*Pattern:\s+(\S+)", t, str)
            status = num(r"^STATUS: (.*)$", t, str) or "MISSING"
            rows.append({"bench": bench, "job": job, "task": task, "file": os.path.basename(p),
                         "dataset": num(r"^\s*Dataset:\s+(\S+)", t, str),
                         "pattern_name": name + ".graph" if bench == "imsm" and name else name,
                         "status": status.split(" (")[0], "exit_detail": status.split(" (")[1].rstrip(")") if " (" in status else "",
                         "elapsed_ms": num(r"^ELAPSED_MS: (\d+)", t),
                         "index_status": num(r"^INDEX_STATUS: (\w+)", t, str),
                         "index_ms": num(r"^Eigenvalue calculation time for \d+is : (\d+)", t),
                         "index_wall_ms": num(r"^INDEX_MS: (\d+)", t), "index_bytes": num(r"^INDEX_BYTES: (\d+)", t),
                         "count": m.group(1) if m else None,
                         "total_ms": float(m.group(2)) * 1e3 if m else None,
                         "preprocessing_ms": float(m.group(4)) * 1e3 if m else None,
                         "enumerate_ms": float(m.group(3)) * 1e3 if m else None,
                         "candidates": int(m.group(5)) if m else None})
    return pd.DataFrame(rows)


INE_LOGS = [  # (sweep, log glob): INE (Dahm et al., ICPR 2012), our implementation (INE/), one log per instance
    ("filter", "results/ine_filter_20261223/logs/*/*/*.out"),   # --filter-only, 1800 s
    ("enum", "results/ine_enum_20261223/logs/*/*/*.out"),       # --max-embeddings 100000, 1800 s
]


def ine_runs():
    """INE's runs: logs/<bench>/<dataset>/<instance>.out. filter_ms is its whole iterative elimination (every
    pass's features of both graphs and compatibility matrix); avg/min/max_candidates are per pattern vertex. A run
    is refuted when INE rejects the instance (fewer data vertices left than pattern vertices: "Isomorphism not
    possible", no candidate lines) or a pattern vertex has no candidate left; avg_candidates is then 0. Enumeration
    runs also have search_ms (VF2 on the reduced graph; none when rejected), search_states and count (matches found,
    stopped at the limit). A run still in progress has no STATUS line and is recorded as MISSING."""
    rows = []
    for sweep, pattern in INE_LOGS:
        for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
            t = read(p)
            bench, dataset = p.split(os.sep)[-3:-1]
            rejected = "Isomorphism not possible" in t
            m = re.search(r"^Remaining data vertices: (\d+) of (\d+)", t, re.M)
            avg, mn = num(r"^Avg candidates per vertex: ([\d.]+)", t), num(r"^Min candidates for a vertex: (\d+)", t)
            refuted = rejected or mn == 0
            rows.append({"bench": bench, "sweep": sweep, "dataset": dataset,
                         "pattern_name": os.path.basename(p)[:-len(".out")],
                         "status": num(r"^STATUS: (\w+)", t, str) or "MISSING", "elapsed_ms": num(r"^ELAPSED_MS: (\d+)", t),
                         "read_ms": num(r"^Total loading time: ([\d.]+)", t),
                         "filter_ms": num(r"^Total filtering time: ([\d.]+)", t),
                         "iterations": num(r"^Iterations: (\d+)", t),
                         "remaining": int(m.group(1)) if m else None, "data_vertices": int(m.group(2)) if m else None,
                         "rejected": rejected, "refuted": refuted,
                         "avg_candidates": 0.0 if refuted else avg, "min_candidates": mn,
                         "max_candidates": num(r"^Max candidates for a vertex: (\d+)", t),
                         "search_ms": num(r"^Total searching time: ([\d.]+)", t),
                         "search_states": num(r"^Search states: (\d+)", t),
                         "count": num(r"^Matches found: (\d+)", t),
                         "limit_reached": num(r"^Match limit: \d+ \((reached|not reached)\)", t, str)})
    return pd.DataFrame(rows)


PILOS_MEM_LOGS = [  # (bench, log glob): pilos_enum_array.sbatch MEASURE_MEM=1, SOTA/_baseline_test_scripts/submit_pilos_mem.sh
    ("imsm", "imsm-analysis/logs/enum_mem_20261219/pilos/pilos_*_[0-9]*.out"),
    ("mccreesh", "mccreesh-analysis/logs/enum_mem_20261219/pilos/pilos_*_[0-9]*.out"),
]


def pilos_mem():
    """Pilos's peak resident memory (GNU time, graph loading included) on the memory sample's instances, the
    enumeration sweep's settings. Its index build and its query are separate processes: index_mb and query_mb are
    each one's peak, peak_mb the larger (the other systems build their indexes in the process they are measured in).
    Pattern names are as in enum_mem_all8.csv (the instance list's)."""
    rows = []
    for bench, pattern in PILOS_MEM_LOGS:
        for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
            t = read(p)
            job, task = job_task(p)
            index_kb, query_kb = num(r"^INDEX_MAXRSS_KB: (\d+)", t), num(r"^MAXRSS_KB: (\d+)", t)
            mb = [float(k) / 1024 for k in (index_kb, query_kb) if k is not None]
            status = num(r"^STATUS: (.*)$", t, str) or "MISSING"
            rows.append({"bench": bench, "tool": "Pilos", "job": job, "task": task, "file": os.path.basename(p),
                         "dataset": num(r"^\s*Dataset:\s+(\S+)", t, str),
                         "pattern_name": num(r"^\s*Pattern:\s+(\S+)", t, str),
                         "status": status.split(" (")[0], "index_status": num(r"^INDEX_STATUS: (\w+)", t, str),
                         "index_mb": float(index_kb) / 1024 if index_kb is not None else None,
                         "query_mb": float(query_kb) / 1024 if query_kb is not None else None,
                         "peak_mb": max(mb) if mb else None,
                         "count": num(r"^Matches: (\d+)", t)})
    return pd.DataFrame(rows)


def glasgow_count():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "mccreesh-analysis", "logs", "glasgow_count", "*.txt"))):
        kv = dict(re.findall(r"^(\w+) = (.*)$", read(p), re.M))
        for k in ("command", "commandline", "pattern_file", "target_file"):
            kv.pop(k, None)
        rows.append({"file": os.path.basename(p), **kv})
    return pd.DataFrame(rows)


GLASGOW_LOGS = [  # (bench, sweep, log glob): results/glasgow_labelled_20261223 (run_one.py, run_one_unlabelled.py)
    ("imsm", "enum", "results/glasgow_labelled_20261223/logs/enum/*/*.txt"),        # --solution-limit 100000
    ("imsm", "count", "results/glasgow_labelled_20261223/logs/count/*/*.txt"),      # --count-solutions
    ("mccreesh", "enum", "results/glasgow_labelled_20261223/logs/enum_unlabelled/*/*.txt"),
]
GLASGOW_LIMIT = 100000


def glasgow_runs():
    """The Glasgow solver's enumeration runs (both benchmarks) and counting runs (labelled), non-induced, sequential,
    --timeout 1800; labelled graphs as vertex-labelled LAD (edge labels dropped: the selected patterns have none).
    status: COMPLETED (decided, or the enumeration reached the 10^5 limit: Glasgow then reports "aborted" with
    solution_count = 10^5), OOM (killed by SLURM's 120 G limit, exit -9 well before 1800 s: every run on DBLP, EU2005,
    Patents and YouTube), TIMEOUT (its own timeout, or the runner's guard past it), ERROR (anything else).
    runtime_ms is Glasgow's own `runtime` (after reading the graphs, whole ms), search_ms its `search_time` (the
    search alone; runtime - search is its preprocessing: supplemental graphs, domains), count its solution count
    (0 when unsatisfiable), nodes its search nodes."""
    rows = []
    for bench, sweep, pattern in GLASGOW_LOGS:
        for p in sorted(glob.glob(os.path.join(ROOT, pattern))):
            kv = {}
            for line in read(p).splitlines():
                m = re.match(r"^(\w+) = (.*)$", line)
                if m and m.group(1) not in kv:
                    kv[m.group(1)] = m.group(2)
            code = int(kv.get("exit_code", "1"))
            st, n = kv.get("status"), kv.get("solution_count")
            n = int(n) if n not in (None, "") else None
            if "exit_code" not in kv:
                status = "MISSING"
            elif code == 0 and st in ("true", "false"):
                status = "COMPLETED"
            elif code == 0 and st == "aborted" and sweep == "enum" and n is not None and n >= GLASGOW_LIMIT:
                status = "COMPLETED"
            elif code == -9 and float(kv.get("wall_s", "0")) < 1800:
                status = "OOM"
            elif code == -9 or (code == 0 and st == "aborted"):
                status = "TIMEOUT"
            else:
                status = "ERROR"
            if st == "false":
                n = 0
            name = os.path.splitext(os.path.basename(p))[0]
            rows.append({"bench": bench, "sweep": sweep, "dataset": os.path.basename(os.path.dirname(p)),
                         "pattern_name": name + (".graph" if bench == "imsm" else ""), "status": status,
                         "glasgow_status": st, "exit_code": code, "count": n,
                         "limit_reached": sweep == "enum" and n is not None and n >= GLASGOW_LIMIT,
                         "runtime_ms": kv.get("runtime"), "search_ms": kv.get("search_time"),
                         "nodes": kv.get("nodes"), "wall_s": kv.get("wall_s")})
    return pd.DataFrame(rows)


def index_build_logs():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "imsm-analysis", "logs", "index_build_times", "*.out"))):
        for m in re.finditer(r"^(INDEX|LOADSPLIT|IOINDEX) (\S+) (.*)$", read(p), re.M):
            r = {"file": os.path.basename(p), "kind": m.group(1), "path": m.group(2)}
            r.update({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m.group(3))})
            rows.append(r)
    return pd.DataFrame(rows)


def labelled_graphs():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "dataset-imsm", "data", "*.graph"))):
        name = os.path.basename(p)[:-6]
        if name == "test":
            continue
        n = m = 0
        labels = set()
        with open(p) as f:
            for line in f:
                c = line[:2]
                if c == "e ":
                    m += 1
                elif c == "v ":
                    n += 1
                    labels.add(line.split()[2])
        rows.append({"dataset": name, "vertices": n, "edges": m, "mean_degree": 2 * m / n, "labels": len(labels)})
    return pd.DataFrame(rows)


FIXPOINT_CHECK = "results/fixpoint_check_20261220"


def unlabelled_filter_no_orbit():
    """The unlabelled orbit-free fixpoint sweep, with the round-1 stopping fix applied.

    The sweep's binary stopped after round 1 whenever round 1 removed no candidate, although contracting the data
    graph to the candidates could let NLF and arc consistency remove more (fixed in FilterEngine::run). The 47 pairs
    for which that could matter were rerun (FIXPOINT_CHECK, run_no_orbit.sbatch: the sweep's binary reproduces every
    one; the fixed binary with --single-induction, as the sweep ran). Their outcome, rounds and candidates come from
    the fixed run, parsed as parse_no_orbit_logs.py does; their times are the sweep's, scaled by the fixed run's total
    filtering time over the unfixed one's (both from the same job), so they stay comparable with the other pairs."""
    sys.path.insert(0, os.path.join(ROOT, "mccreesh-analysis", "scripts"))
    from filter_log_common import outcome, stats_blocks, total_ms

    d = pd.read_csv(os.path.join(ROOT, "mccreesh-analysis/csv/filter_efficacy_no_orbit_results.csv"))
    rerun = pd.read_csv(os.path.join(ROOT, FIXPOINT_CHECK, "instances_no_orbit.csv"))
    logs = os.path.join(ROOT, FIXPOINT_CHECK, "logs")
    for r in rerun.itertuples():
        i = d.index[(d.dataset == r.dataset) & (d.pattern_name == r.instance)]
        assert len(i) == 1, (r.dataset, r.instance)
        i = i[0]
        name = f"g{r.graphlet_size}/{r.dataset}_{r.instance}.out"
        fixed, unfixed = read(os.path.join(logs, "after_single_no", name)), read(os.path.join(logs, "before_single_no", name))
        oc, stage, rnd = outcome(fixed)
        sj = stats_blocks(fixed, "Semi-Join")
        conv = re.search(r"Filtering converged after (\d+) iterations", fixed)
        final = sj[-1][0]
        round3 = sj[min(2, len(sj) - 1)][0]
        if oc == "refuted":
            final = 0.0
            if rnd <= 3:
                round3 = 0.0
        scale = total_ms(fixed) / total_ms(unfixed)
        for col in ("nlf_ms_total", "semijoin_ms_total", "total_filter_ms"):
            d.loc[i, col] = d.loc[i, col] * scale
        d.loc[i, ["outcome", "refuted_stage", "refuted_round", "n_rounds", "avg_cand_final", "avg_cand_after_round3"]] = [
            oc, stage, rnd, int(conv.group(1)) if conv else rnd, final, round3]
    base = d["avg_cand_after_semijoin_baseline"]
    d["reduction_vs_semijoin"] = 1 - d["avg_cand_final"] / base
    d["reduction_vs_semijoin_round3"] = 1 - d["avg_cand_after_round3"] / base
    return d


PARSED = {
    "unlabelled_filter_no_orbit.csv": unlabelled_filter_no_orbit,
    "iterorbit_runs.csv": iterorbit_runs,
    "orbitsi_published_runs.csv": orbitsi_published_runs,
    "glasgow_count.csv": glasgow_count,
    "glasgow_runs.csv": glasgow_runs,
    "graphql_runs.csv": graphql_runs,
    "pilos_runs.csv": pilos_runs,
    "pilos_mem.csv": pilos_mem,
    "ine_runs.csv": ine_runs,
    "index_build_logs.csv": index_build_logs,
    "labelled_graphs.csv": labelled_graphs,
}


def main(only=None):
    if not os.path.isdir(os.path.join(ROOT, "imsm-analysis")):
        sys.exit(f"{ROOT} is not the experiments' workspace: set ITERORBIT_EXPERIMENTS")
    os.makedirs(DATA, exist_ok=True)
    manifest = []
    for name, src in COPIED.items():
        if only and name not in only:
            continue
        s = os.path.join(ROOT, src)
        if not os.path.exists(s):
            print(f"MISSING {src}", file=sys.stderr)
            continue
        with open(s) as f:
            text = f.read()
        write_csv(name, text)
        rows = sum(1 for _ in csv.reader(text.splitlines())) - 1
        manifest.append({"file": name, "kind": "copied", "source": src, "rows": rows})
        print(f"copied  {name:42s} {rows:7d} rows  <- {src}")
    for name, build in PARSED.items():
        if only and name not in only:
            continue
        d = build()
        write_csv(name, d.to_csv(index=False))
        manifest.append({"file": name, "kind": "parsed", "source": build.__name__, "rows": len(d)})
        print(f"parsed  {name:42s} {len(d):7d} rows")
    if not only:
        pd.DataFrame(manifest).to_csv(os.path.join(DATA, "MANIFEST.csv"), index=False)


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
