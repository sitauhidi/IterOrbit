# Counting-overflow verification

The labelled and unlabelled counting experiments reported counts that did not fit their counters:

- **IterOrbit:** on two instances (Human `query_dense_16_143`, SI `si6_bvg_b03m_800-si6_b03m_m800.06`) the count
  exceeds 2^63 - 1. These were reported as INT64_MAX in five runs: default, induced and symmetry-only ablation.
- **VEQ:** four labelled counts wrapped in its unsigned 32-bit counter.

This directory recovers the exact counts and shows that the original runtimes measure the same search.

| File | Contents |
|---|---|
| `REPORT.md` | The verification report: summary, source evidence, per-run results, runtime equivalence, impact on the paper's statistics, reproduction steps. |
| `counting_overflow_verification.csv` | One row per affected run: original job, status, runtime and reported count, reduced count, symmetry multiplier, exact count, verdict. Exact counts are decimal strings; read them as integers, not floats. |
| `checks.txt` | The 81 pass/fail checks behind the report (all pass). |
| `verify.patch` | Reporting-only patch to IterOrbit at commit 7498106. It prints the count before the symmetry multiplication, the multiplier, the exact 128-bit product and the orbit size of every imposed symmetry level. The search is unchanged. |
| `veq_wide.patch` | Widens VEQ's `embedding_cnt` and subtree-count table `TM` to 64 bits. The one branch on `TM` keeps its 32-bit semantics, and it counts the entries where the 32-bit and 64-bit tests would differ (`zero_wraps`). |
| `clique_count.cpp` | Independent check for Human `query_dense_16_143`. That pattern is K16 with one label-1 and fifteen label-9 vertices, so its count is 15! x the number of 15-cliques among the label-9 neighbours of each label-1 vertex. |

## Exact counts

| Instance | Exact count |
|---|---|
| Human `query_dense_16_143` (non-induced) | 28,561,276,789,613,568,000 |
| SI `si6_b03m_m800.06` (non-induced) | 89,474,851,218,338,611,200 |
| SI `si6_b03m_m800.06` (induced) | 44,737,425,609,169,305,600 |
| DBLP `query_dense_16_45` (VEQ) | 4,342,707,210,240 |
| DBLP `query_dense_16_105` (VEQ) | 166,219,316,072 |
| Human `query_sparse_20_191` (VEQ) | 845,095,680,000 |
| Human `query_dense_20_191` (VEQ) | 126,764,352,000 |

## Building the verification binaries

```bash
# IterOrbit with the reporting patch (run from the root of this repository)
P=$PWD/verification/count_overflow
git worktree add ../iterorbit-verify 7498106
cd ../iterorbit-verify && patch -p1 < $P/verify.patch
make BUILD_DIR=build_verify

# VEQ with 64-bit counters: Sun et al.'s SubgraphMatching framework at eb3ab43 (EvaluateQuery.cpp is the same in
# the candidate-printing build the paper used)
cd SubgraphMatching/vlabel/matching && patch -p0 < $P/veq_wide.patch
cd .. && mkdir build && cd build && cmake .. && make SubgraphMatching.out

# Clique counter
g++ -std=c++17 -O3 -march=native -o clique_count clique_count.cpp
./clique_count human.graph 1 9 15     # prints CLIQUES 21841276
```

To run the patched IterOrbit, add `--search-stats` to the original command line, plus
`--single-induction --no-edge-thinning --no-label-index` to reproduce the October 4 binary's behaviour.
REPORT.md section F has the exact command lines.

The binaries that produced the paper's counting results were built from uncommitted source on 2026-10-04
(md5 `7b4bd4064eadb075ac7fa82e4d7fdae5`) and 2026-10-19 (induced runs). REPORT.md B.1 says how equivalence with the
verification build was established: rerunning the originals and comparing their per-depth search statistics.
