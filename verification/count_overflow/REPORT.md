# Counting-overflow verification: IterOrbit's saturated counts and VEQ's 32-bit wraps

2026-12-23. Every pass/fail claim below is a line of `checks.txt` (81/81 pass), written by `make_report.py` from
the logs in `logs/` and the original sweep logs. The exact counts are in `counting_overflow_verification.csv`, as
decimal strings. No original log, CSV, binary or paper file was modified.

## A. Executive summary

1. **Did IterOrbit complete the exhaustive search correctly?** Yes, in all five runs used in the paper. Each original
   binary was rerun with `--search-stats` and reproduced its sweep log: the same symmetry levels, multiplier, index
   entries and saturated count. Each rerun also builds the same search tree as a separate verification build: the
   same matching order and, at every depth, the same number of nodes and local candidates. The verification build
   prints the count before multiplication. For Human query_dense_16_143, a standalone clique counter that shares no
   code with IterOrbit gives the same count.
2. **Was the overflow confined to the final multiplication or result representation?** Yes. The only overflow is the
   conversion of R × M, computed exactly in `__int128`, into a 64-bit `long long`. It happens in `SearchEngine::run()`
   after `backtrack()` has returned (SearchEngine.cpp:408–412). No timed work follows it. Within the counted region,
   the overflow is just one comparison and a store.
3. **Were any intermediate counters affected?** No. The reduced counts R are 21,841,276 (Human), 24 (SI6) and 12
   (SI6 induced), far below 2^63. A build with UBSan signed-overflow checks gives the same trees and counts with no
   runtime error. The match count steers the search only through the match limit (0) and CBJ, which is off in
   every affected run.
4. **Was symmetry truncation sound?** Yes.
   - Human: not truncated. The pattern is K16 with one vertex of label 1 and fifteen of label 9, so M = 15!.
   - SI6: truncated by the 2^62 cap after 42 levels. The cap is checked *before* a level's constraints are added
     (Symmetry.cpp:220). So the constraints imposed are exactly the 42 levels whose orbit sizes multiply to M =
     3,728,118,800,764,108,800, and checks.txt verifies that product. Stopping a Grochow–Kellis chain early leaves a
     sound and exact R × M.
   - Two matching orders impose the levels in different sequences and visit different trees, yet give the same R and M.
5. **What are the exact embedding counts?**

   | Instance | Search | R | M | Exact count |
   |---|---|---|---|---|
   | Human query_dense_16_143 | non-induced | 21,841,276 | 15! = 1,307,674,368,000 | **28,561,276,789,613,568,000** |
   | SI si6_bvg_b03m_800-si6_b03m_m800.06 | non-induced | 24 | 3,728,118,800,764,108,800 | **89,474,851,218,338,611,200** |
   | SI si6_bvg_b03m_800-si6_b03m_m800.06 | induced | 12 | 3,728,118,800,764,108,800 | **44,737,425,609,169,305,600** |
   | DBLP query_dense_16_45 (VEQ) | non-induced | | | **4,342,707,210,240** |
   | DBLP query_dense_16_105 (VEQ) | non-induced | | | **166,219,316,072** |
   | Human query_sparse_20_191 (VEQ) | non-induced | | | **845,095,680,000** |
   | Human query_dense_20_191 (VEQ) | non-induced | | | **126,764,352,000** |

   These counts are 3.1×, 9.7× and 4.9× 2^63, respectively. Each symmetry-only ablation run has the same count as the
   default run of the same instance.
6. **Can the original IterOrbit runtimes be retained?** Yes. See D. The timed search is the search that produces the
   exact count, and the reruns reproduce the original times (Human search 55,772 ms against 55,773 ms in the sweep).
7. **Can the original VEQ runtimes be retained?** Yes. The 64-bit copy of VEQ's counters shows that no subtree count
   ever wrapped to exactly 0, which is the only way a wrap could change VEQ's branching. It makes exactly the sweep's
   number of recursive calls on all four instances. Its counts equal IterOrbit's, and RapidMatch's where RapidMatch
   finished. Only VEQ's printed total wrapped.
8. **Are any additional experiments necessary?** No.
9. **Which manuscript statistics must change?** None, if the runtimes are retained (scenario A, recommended). Only
   the description of the count validation needs to change; see G. With conservative exclusion (scenario B), the
   values in E change.

**Limit of the evidence.** The two SI6 counts are confirmed only by IterOrbit's own code: two builds, two
compilations and three matching orders. No other system completed SI6; Glasgow and every baseline timed out on it.
The Human count also has the independent clique counter, and the VEQ counts have IterOrbit's and RapidMatch's.

**No other correctness problem was found.** One reporting issue: the analysis reads counts as float64, which cannot
hold INT64_MAX exactly. Every other count above 2^53 in the data happens to be exactly representable, and no
comparison between systems involves one, so the existing count checks were exact (see B.5).

## B. Source-level evidence

**B.1 Revisions.**
- The Oct-4 binary (`imsm-analysis/logs/accelerated_profiling_array/orbitsi_snapshot`, md5 7b4bd406…) was built from
  d96840b plus uncommitted changes; its exact source is not in git. It ran the labelled and unlabelled counting
  sweeps and the ablation.
- The induced run used `mccreesh-analysis/logs/e2e_induced/orbitsi_snapshot`, built from 2e13833 plus uncommitted
  changes on Oct 19.
- Static reading used `src/ea211df` (Oct 12, the first commit with the search accelerations), `src/2e13833` and
  `src/7498106` (Oct 20). Their counting code is identical apart from the match limit added in 7498106, which is 0
  unless `--max-embeddings` is given.
- The verification build is 7498106 plus `verify.patch`, which only prints values. Because the Oct-4 source is
  missing, equivalence is shown by behaviour: rerunning the original binaries and comparing their search trees with
  the verification build (C, D).

**B.2 Where the count is formed** (src/7498106/src/SearchEngine.cpp):
```cpp
// 403-412, SearchEngine::run()
if (enable_cbj) { backtrack_cbj(0); } else { backtrack(0); }
if (symmetry_multiplier > 1) {
    const __int128 total = static_cast<__int128>(match_count) * symmetry_multiplier;
    count_overflow = total > static_cast<__int128>(INT64_MAX);
    match_count = count_overflow ? INT64_MAX : static_cast<long long>(total);
}
```
- During the search, `match_count` (signed 64-bit) changes only through `++match_count` (lines 524, 565) and
  `match_count += countLastLevel(...)` (535, 592).
- `countLastLevel` (494–522) returns the number of local candidates minus those already in use. That number is
  bounded by a list length.
- The count is read in only two places: `match_limit > 0 && match_count >= match_limit` (528, 569), where
  match_limit is 0 in every run (the option did not exist on Oct 4), and the CBJ comparison at line 631, which runs
  only with `--cbj` (off in all affected runs).
- main.cpp:334 prints the overflow warning to stderr (the sweeps' `.err` files, all five of which contain it).

**B.3 Multiplier** (src/7498106/src/Symmetry.cpp):
```cpp
// 220-221
if (result.multiplier > (uint64_t{1} << 62) / size) { result.truncated = true; break; }
result.multiplier *= size;
```
- The `break` comes before the level's constraints are recorded, so M is exactly the product of the orbit sizes of
  the imposed levels, and M ≤ 2^62. Since R < 2^63, R × M < 2^125 fits in `__int128`.
- The work budget (lines 35, 178, 207) also drops a level rather than imposing it partly.
- Orbits come from automorphisms that are checked against labels, degrees and edges, so every imposed constraint is
  valid.

**B.4 VEQ** (SOTA/SubgraphMatchingSurvey-candprint/vlabel/matching/EvaluateQuery.cpp, binary md5 d79968f9…,
unchanged since 2026-09-24):
- `exploreVEQStyle` declares `ui embedding_cnt` (line 1895) and `ui** TM` (line 1914, the subtree-count table), both
  32-bit.
- TM's only effect on control flow is `if (TM[u][cur_idx] != 0)` (line 2262).
- `veq_wide.patch` widens both to `uint64_t` but keeps the 32-bit branch, `static_cast<ui>(TM[u][cur_idx]) != 0`. It
  counts the entries where the 32-bit and 64-bit tests would disagree (`zero_wraps`).
- Therefore the original search and the wide search are identical if zero_wraps = 0, and the equal call counts
  confirm it.

**B.5 Analysis precision.** `build_data.py` and `analysis.py` read counts with Python `float()`:
- INT64_MAX is read as 2^63 (inexact). The si2 counts 8,416,211,754,811,392,000 and 4,208,105,877,405,696,000 and the
  VEQ references are exactly representable as float64.
- Count agreement between systems is only ever checked where both counts are below 2^53, or for these exactly
  representable values. So no comparison was affected.
- The CSVs store counts in scientific notation. That is lossless here, but only by luck of the data.

## C. Instance-level verification

| Run (paper use) | Original job | Original count | Original own-timer ms (search) | Rerun original binary: search ms | Tree identical orig/verify/UBSan | Exact count |
|---|---|---|---|---|---|---|
| Human dense_16_143, labelled counting | 10109697_393 | INT64_MAX | 55,774 (55,773) | 55,772 | yes, 16 depths, 109,210,200 nodes | 28,561,276,789,613,568,000 |
| Human dense_16_143, ablation symmetry only | 10114951_21 | INT64_MAX | 57,062 (57,061) | 57,275 | yes, 109,210,200 nodes | 28,561,276,789,613,568,000 |
| SI6, unlabelled counting | 10109698_394 | INT64_MAX | 275.0 (2.9) | 2.1 | yes, 480 depths, 3,288 nodes | 89,474,851,218,338,611,200 |
| SI6, ablation symmetry only | 10114951_103 | INT64_MAX | 275.0 (2.1) | 1.4 | yes, 3,288 nodes | 89,474,851,218,338,611,200 |
| SI6, induced counting | 10268440_394 | INT64_MAX | 129.4 (6.5) | 5.8 | yes, 1,947 nodes | 44,737,425,609,169,305,600 |
| si2 (not saturated; > 2^53) | 10109698_465 | 8,416,211,754,811,392,000 | 108.4 | | verify build: same count | 8,416,211,754,811,392,000 |
| si2 induced (not saturated) | 10268440_465 | 4,208,105,877,405,696,000 | 49.8 | | verify build: same count | 4,208,105,877,405,696,000 |

Own-timer ms means filter + order + symmetry + search, the paper's measure. For SI6, the symmetry timer (≈257 ms)
dominates and does not depend on the count.

| VEQ run | Original job | Original count | Sweep enum s | Rerun original / 64-bit enum s | Call count (sweep = rerun = 64-bit) | zero_wraps | TM entries ≥ 2^32 | Exact count = IterOrbit's |
|---|---|---|---|---|---|---|---|---|
| DBLP dense_16_45 | 10008851_35 | 495,273,984 | 196.5 | 195.9 / 198.5 | 100,513,788 | 0 | 53 | 4,342,707,210,240 |
| DBLP dense_16_105 | 10008851_91 | 3,010,558,824 | 762.2 | 763.1 / 736.7 | 473,977,292 | 0 | 25 | 166,219,316,072 |
| Human sparse_20_191 | 10008851_342 | 3,282,089,984 | 0.54 | 0.62 / 0.61 | 416,184 | 0 | 54 | 845,095,680,000 |
| Human dense_20_191 | 10008851_391 | 2,210,300,416 | 0.18 | 0.22 / 0.22 | 88,398 | 0 | 18 | 126,764,352,000 |

Each original VEQ count equals the exact count mod 2^32. The brief's DBLP dense_16_45 reference (4,342,709,840,240)
was mistyped; the CSV value 4,342,707,210,240 is the one that matches.

Cross-checks (checks.txt):
- **Default vs symmetry-only:** each instance's two runs have the same tree and count. The edge-orbit filter removed
  no index entry: 104,820 of 104,820 and 2,451 of 2,451.
- **Matching orders:** the orbit and core-orbit orders give the same exact counts, with different trees (Human
  109,210,242 nodes, SI6 1,401 against 3,286).
- **Human:** 21,841,276 cliques × 15!, from `clique_count`.
- **Induced vs non-induced:** induced ≤ non-induced.

Supplementary saturated runs, not used in the paper, are listed in the CSV and were not rerun: the resweep_20261017
runs and the OrbitSI-filter sweep runs on Human and SI6. The single-pass oracle runs are also not in the paper.

## D. Runtime equivalence

The measured work is the work needed for the exact count:
- **Same search:** each original binary, rerun on the same input with the same flags, reproduces its sweep's output
  and times (Human 55,772 ms against 55,773 ms; VEQ within run-to-run noise). It builds a search tree identical,
  depth by depth, to the verification build's. In that build, the exact count is R × M of the same R.
- **Branching and pruning:** identical, since the match count is read only by the match limit (0) and CBJ (off), and
  VEQ's TM test never saw a wrapped zero.
- **Termination:** the search ends when backtracking is exhausted, not on a count. The "Search nodes" totals are equal.
- **Arithmetic:** the only difference is in the final representation. IterOrbit performs one 128-bit multiplication,
  one comparison and one store; computing the exact value costs the same, since it is the same `__int128`. VEQ's
  32-bit vs 64-bit additions are a negligible difference (enumeration times within ±4%, both directions).
- **Computational cost:** same tree, same candidates and same order, so the cost is the same apart from timing noise.

Conclusion: retaining the original runtimes is justified by evidence, not assumed.

## E. Experimental impact

Computed by `impact.py` with analysis.py's own functions on patched copies of the data. Full output:
`impact_A.txt`, `impact_B.txt`, `impact_diff.txt`.

**Scenario A (recommended): verified runtimes retained, exact counts recorded.** No number in the paper changes:
completions, fastest counts, speed-ups, shifted geometric means, ablation and figures are all unchanged. "0 count
mismatches" remains true. The verified exact counts should replace INT64_MAX in the verification table only; the raw
data stay as they are.

**Scenario B: every saturated or wrapped run excluded.**

| Result | A | B |
|---|---|---|
| Labelled counting, IterOrbit completed / fastest (of 5) | 472 / 363 | 471 / 364 |
| VEQ completed / fastest | 347 / 26 | 343 / 22 |
| OrbitSI / RM fastest | 29 / 63 | 30 / 64 |
| IterOrbit speed-up over VEQ (no acc.) | 14.41× (14.24×) | 15.42× (15.23×) |
| Speed-ups over OrbitSI, RM, DP-iso, CaLiG | 3.00, 3.10, 8.95, 33.21× | unchanged |
| Geo mean over the baselines | 9.24× | 9.35× |
| Six-system table: IterOrbit / VEQ fastest | 165 / 27 | 166 / 23 |
| IterOrbit over VEQ, all-pairs | 8.41× (317/19) | 8.94× (317/15) |
| Completed by none of the six (labelled) | 313 | 314 |
| Unlabelled counting, IterOrbit completed / fastest | 444 / 102 | 443 / 101 |
| Unlabelled completed by IterOrbit only (of six) | 8 | 7 |
| Glasgow table: SI / all completed by IterOrbit | 95 / 444 | 94 / 443 |
| Glasgow: only IterOrbit | 9 | 8 |
| Glasgow speed-ups (1.67×, SI 4.13×) | | unchanged |
| Induced: IterOrbit completed (SI) | 473 (98) | 472 (97) |
| Induced: jointly completed / speed-up | 467 / 1.27× | unchanged |
| Accelerations end to end: extra completions labelled / unlabelled | +9 / +10 | +8 / +9 |
| Accelerations: speed-up over no acc. | 1.13× / 1.14× | unchanged |
| Ablation subset: instances (symmetric) | 67 (60) | 65 (58) |
| Ablation: edge only / symmetry only / both | 1.25 / 11.99 / 14.33× | 1.26 / 10.73 / 12.93× |
| Ablation labelled: symmetry / both | 3.88 / 3.85× | 3.67 / 3.64× |
| Ablation unlabelled: symmetry / both | 57.68 / 89.48× | 48.47 / 77.06× |
| Ablation: edge filter on Scalefree | 28× | unchanged |

- **Fastest system on VEQ's four instances:** VEQ in scenario A. In B, IterOrbit is fastest on 2 of them, OrbitSI on 1
  and RM on 1.
- **Ablation subset selection:** it consists of the instances whose end-to-end result changed. It is unchanged in A.
  In B it loses the two saturated instances.
- **Jointly verified exact counts:** A adds 4 VEQ counts that agree with IterOrbit. The 3 recovered IterOrbit counts
  have no second system to agree with, since no other system completed them.
- **Figures:** unchanged in A. In B, cactus.pdf loses one completion per benchmark for IterOrbit and four for VEQ,
  and the e2e_phases.pdf counting bars shift slightly. Neither was regenerated, as instructed.

## F. Reproducibility

All files are in `results/count_overflow_20261223/`:
- **Builds** (`build.sbatch`, job 11386987, smoke test "BUILD OK"):
  - `make BUILD_DIR=build_verify` on `verify_src/` (7498106 + `verify.patch`) → `bin/iterorbit_verify`.
  - The same source with `-O1 -fsanitize=signed-integer-overflow,shift` → `bin/iterorbit_diag`.
  - `clique_count.cpp` → `bin/clique_count`.
  - `veq_wide/vlabel` (candprint + `veq_wide.patch`, cmake + `make SubgraphMatching.out`) → `bin/veq_wide`.
  - md5s are in `logs/build_11386987.out`; every run log records its binary's md5.
- **Runs:** `run.sbatch` + `tasks.tsv`, 32 tasks with their exact command lines; NUMA-pinned, 16 CPUs,
  OMP_NUM_THREADS=16. Job 11386988 ran tasks 17–31 (VEQ, order variants, cliques). Tasks 0–16 failed at argument
  parsing (`--verbose` is incompatible with `--count-only`); their logs are kept in `logs/failed_verbose_11386988/`.
  They were rerun without `--verbose` as job 11388219. Logs: `logs/<task>.log`.
- **Original flags kept:**
  - The original binaries were rerun with the sweeps' exact flags plus `--search-stats`.
  - The verification build adds `--single-induction --no-edge-thinning --no-label-index`, which select the Oct-4
    behaviour (edge thinning and the label index did not exist on Oct 4).
  - The induced comparison uses the verify build's defaults (thinning on, label index on, double induction), which
    match the Oct-19 binary.
- **Inputs:**
  - Human: dataset-imsm/data/human.graph and patterns/human/query_dense_16_143.graph.
  - SI6 and si2: dataset-mccreesh-graph/si/si{6,2}_bvg_b03m_800/si{6,2}_b03m_m800.{06,09}/{target,pattern}.graph.
  - VEQ: dataset-imsm/data/{dblp,human}.graph and the four patterns. The sweep used the older `dataset/` path with
    the same files; the rerun reproduced its counts.
- **Report:** `python3 make_report.py` (plain python3) regenerates `counting_overflow_verification.csv` and
  `checks.txt`. `python3 impact.py` (needs pandas, numpy and scipy, as the system python3 has; plus LaTeX for
  analysis.py's style) regenerates E.
- **To reproduce independently:** build as above, run the 32 tasks of `tasks.tsv`, then run `make_report.py`. Expect
  81/81 PASS.

## G. Recommended manuscript wording

Shortest accurate version, for the paragraph that reports agreement of the counts (e.g. after "0 count mismatches"):

> Two IterOrbit counts exceed $2^{63}-1$ (Human \texttt{query\_dense\_16\_143} and SI \texttt{si6\_b03m\_m800.06}, also
> in the induced and ablation runs) and were saturated in the reported output; four VEQ counts above $2^{32}$ wrapped
> in its 32-bit counter. We recovered the exact counts by reporting IterOrbit's count before the final multiplication
> by the symmetry factor in 128-bit arithmetic, and by rerunning VEQ with 64-bit counters. In both cases the reruns
> traverse the same search tree as the original runs (identical per-depth node counts for IterOrbit and identical
> recursive-call counts for VEQ), so the original runtimes are retained. The recovered VEQ counts equal IterOrbit's.

If a footnote must distinguish the four categories:
- **Exact in the original runs:** every other count (no other count reached $2^{63}-1$; VEQ's other counts are below $2^{32}$).
- **Recovered by verification:** IterOrbit's 2 instances (5 runs) and VEQ's 4.
- **Runtime retained after the search-equivalence check:** all 9 of these runs.
- **Excluded:** none.

Optional, if exact values are given: Human $2.856\times10^{19}$ (confirmed by an independent clique count), SI
$8.947\times10^{19}$ non-induced and $4.474\times10^{19}$ induced (no other system completed this instance).
