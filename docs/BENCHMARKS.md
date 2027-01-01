# JazzyIndex Performance Benchmarks

Performance analysis of JazzyIndex, `std::lower_bound`, PGM-index, and
RadixSpline across multiple data distributions and index configurations.

## Table of Contents
- [Measured x86 results](#measured-x86-results-2027-01-01)
- [Measured scalar inlining results](#measured-scalar-inlining-results-2026-10-22)
- [Measured single-key correction results](#measured-single-key-correction-results-2026-10-22)
- [Overview](#overview)
- [Measured small-bucket routing results](#measured-small-bucket-routing-results-2026-10-22)
- [Measured routing and batch results](#measured-routing-and-batch-results-2026-10-20)
- [Benchmark Setup](#benchmark-setup)
- [Performance by Segment Group](#performance-by-segment-group)
- [Distribution Analysis](#distribution-analysis)
- [Segment Count Selection Guide](#segment-count-selection-guide)
- [Range Function Benchmarks](#range-function-benchmarks)
- [Running Benchmarks](#running-benchmarks)
- [Key Takeaways](#key-takeaways)

## Overview

JazzyIndex is benchmarked against `std::lower_bound` (binary search) across 9 different data distributions to evaluate:
- **Query performance:** Nanoseconds per lookup
- **Segment count impact:** How 1-512 segments affect performance
- **Distribution sensitivity:** Which data patterns benefit most
- **Query scenarios:** Found (middle/end) vs. Not Found cases

All benchmarks use Google Benchmark on sorted `uint64_t` arrays. The
plots cover 100 to 10,000 elements; the competitive suite extends to one million.

The committed plots and the [x86 results](#measured-x86-results-2027-01-01) come from an Intel i7-13700 on 1 January 2027. The dated 2026 sections come from an Apple M2. All are hardware-specific: re-run the suite on an otherwise idle target machine before using them for capacity planning or release claims.

### Competitive container suite

`benchmark_competitors` runs identical deterministic query streams generated
with 262,144 queries and a 90% target hit probability against:

- JazzyIndex with 64, 256, and 512 segments
- PGM-index with epsilon 16, 64, and 256
- RadixSpline with maximum error 16, 64, and 256, using both 12- and 18-bit radix tables
- `std::lower_bound`
- `std::set` and `std::unordered_set` membership
- Four independent JazzyIndex queries through `find_batch` (256 initial segments)
- A benchmark-side Batch4 wrapper around upstream RadixSpline's single-key `GetSearchBound`, followed by four interleaved bounded corrections (R12/E16 and R18/E16); this is not an upstream RadixSpline batch API

Each lookup reports `index_bytes`, `backing_bytes`, and their sum, `total_bytes`.
JazzyIndex counts its object and allocated metadata capacity. PGM and RadixSpline
use their library-reported metadata sizes, which may exclude spare capacity.
Sorted-array implementations count the backing vector's allocated capacity;
the standard containers own their keys and report live node/bucket allocations
with zero separate backing bytes. Query storage and allocator bookkeeping are
excluded. Construction is benchmarked separately for the learned indexes, with
destruction outside the timed region.

Batch4 timing is **per batch of four queries**: divide its nanoseconds by four
for throughput per query. It does not measure individual query latency.
Every implementation validates its results against `std::lower_bound` before
timing; batch validation checks every lane.
PGM-index and RadixSpline are fetched only when `BUILD_BENCHMARKS=ON` and are
pinned to exact upstream revisions.
Build measurements are serial for all three indexes; PGM-index's optional
OpenMP construction path is intentionally not enabled in this target.

For some synthetic long duplicate runs, preflight found that the upstream
RadixSpline search window did not cover the first occurrence needed by an exact
lower-bound lookup. The competitive suite therefore maps each occurrence to an
order-preserving unique key
(`key * (N + 1) + occurrence`) for every implementation, rejecting an input if
that checked transform would overflow `uint64_t`. The primary JazzyIndex suite
continues to test the original duplicate-heavy data.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON
cmake --build build --target benchmark_competitors

# 10K rows across all distributions
./build/benchmark_competitors

# 10K, 100K, and 1M rows
./build/benchmark_competitors --full-benchmarks
```

These synthetic distributions make implementations directly comparable but do
not replace validation on real application data or SOSD datasets.
The unique-key transform can also interact poorly with integer hashing: on the
tested libc++ implementation, the one-million-key Zipf fixture causes heavy
bucket collisions. Its hash-table result should not be generalized to other
key encodings or hash functions.

## Measured x86 results (2027-01-01)

Commit `47f2195` on an Intel Core i7-13700 running Rocky Linux 10: eight P-cores
fixed at 3.0 GHz, E-cores and Hyperthreading off, CPU mitigations off, 4 KiB pages.
Built with GCC 14.4.1, `-O3 -DNDEBUG`. The benchmark was pinned to one tickless core
on an otherwise idle machine. The fixed clock is well below this chip's turbo speed,
so compare ratios, not nanoseconds, with the M2 sections below.

Each case ran three separate passes of seven randomly interleaved repetitions of at
least 0.1 seconds, with 262,144 queries at a 90% target hit rate. Tables give the
median CPU nanoseconds per query over all 21 samples. PGM, RadixSpline and its batch
column each show their fastest tested configuration. Keys are uniquely encoded.

One million keys:

| Distribution | Jazzy scalar | Jazzy Batch4 / query | Best PGM | Best RadixSpline | Best RadixSpline Batch4 / query | Binary search | Hash set | Tree set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 17.94 | 16.90 | 51.48 | 21.52 (R12/E16) | 15.27 | 184.01 | 13.62 | 468.15 |
| Exponential | 19.61 | 25.93 | 76.70 | 20.89 (R12/E16) | 15.87 | 173.22 | 30.75 | 412.61 |
| Clustered | 53.03 | 44.46 | 99.91 | 58.75 (R18/E16) | 47.38 | 184.21 | 38.53 | 418.94 |
| Lognormal | 20.19 | 26.32 | 80.12 | 21.68 (R12/E16) | 18.17 | 175.44 | 31.35 | 394.46 |
| Zipf | 41.78 | 44.18 | 97.22 | 43.59 (R18/E16) | 40.13 | 182.48 | 31.56 | 420.02 |
| Mixed | 19.08 | 25.35 | 74.07 | 20.80 (R12/E16) | 15.77 | 172.90 | 28.77 | 395.16 |
| Quadratic | 42.94 | 36.22 | 102.54 | 69.65 (R18/E16) | 52.14 | 184.05 | 26.73 | 456.71 |
| ExtremePoly | 44.48 | 43.31 | 100.46 | 60.17 (R18/E16) | 49.71 | 184.34 | 29.94 | 431.97 |
| InversePoly | 50.95 | 44.02 | 100.48 | 57.36 (R18/E16) | 47.20 | 183.85 | 30.71 | 418.41 |

Ten thousand keys:

| Distribution | Jazzy scalar | Jazzy Batch4 / query | Best PGM | Best RadixSpline | Best RadixSpline Batch4 / query | Binary search | Hash set | Tree set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 15.81 | 15.26 | 43.98 | 17.47 (R12/E16) | 12.53 | 94.86 | 6.54 | 111.99 |
| Exponential | 16.39 | 20.06 | 63.25 | 18.16 (R12/E16) | 14.09 | 89.39 | 18.98 | 106.07 |
| Clustered | 40.06 | 34.59 | 66.20 | 48.59 (R18/E16) | 38.65 | 94.70 | 15.10 | 111.96 |
| Lognormal | 17.68 | 21.09 | 66.39 | 19.17 (R12/E16) | 15.21 | 90.59 | 20.79 | 107.98 |
| Zipf | 37.51 | 32.01 | 80.99 | 37.61 (R18/E16) | 31.24 | 94.16 | 15.63 | 108.59 |
| Mixed | 16.41 | 20.11 | 61.40 | 18.00 (R12/E16) | 13.24 | 89.13 | 17.42 | 106.36 |
| Quadratic | 36.23 | 30.06 | 67.81 | 55.86 (R18/E16) | 40.48 | 94.63 | 18.03 | 112.72 |
| ExtremePoly | 31.42 | 29.17 | 78.90 | 47.41 (R12/E16) | 37.27 | 94.73 | 16.75 | 113.58 |
| InversePoly | 39.66 | 31.58 | 78.85 | 45.78 (R12/E16) | 34.46 | 94.56 | 20.16 | 112.63 |

What this shows at one million keys:

- **Binary search:** JazzyIndex is 3.5-10.3 times faster (2.4-6.0 times at 10K).
- **PGM:** JazzyIndex is faster on all nine distributions, at both sizes.
- **RadixSpline, scalar:** JazzyIndex takes 4-38% less time on all nine. At 10K it wins
  eight and ties on Zipf.
- **RadixSpline, Batch4:** faster than JazzyIndex's `find_batch` on Uniform, Exponential,
  Lognormal, Zipf and Mixed. JazzyIndex wins the other four by 6-31%.
- **Hash set:** faster than JazzyIndex on six of nine distributions, at both sizes. It
  answers membership only, and retains 24.5 MB against 8.0-9.1 MB. This is libstdc++;
  the M2 results used libc++, where the hash set lost every comparison.
- **`find_batch` against `find`:** 3-16% less time per query on Uniform, Clustered,
  Quadratic, ExtremePoly and InversePoly. It takes 30-33% more on Exponential, Lognormal
  and Mixed, and 6% more on Zipf.

The largest coefficient of variation was 11% overall, from hash-set cases at 10K.

### Change from the previous version

The same session timed commit `17fa472` alternately with `47f2195`, three passes of five
repetitions each. `47f2195` replaces library calls for rounding and clamping with plain
comparisons, and rewrites `find_batch` for unique unsigned keys.

| | 10K keys | 1M keys |
|---|---:|---:|
| `find` | 11-22% less time | 9-19% less time |
| `find_batch` | 24-43% less time | 14-39% less time |
| Index build | not timed | 0.5-4.4% more time |

Every distribution moved the same way in every pass. These changes have not been measured
on Arm: the dated M2 sections below predate them.

### Compiler target

Rocky's GCC targets x86-64-v3 by default, which includes FMA. Many other toolchains
target baseline x86-64, where each `std::fma` in the lookup becomes a library call.
Rebuilding the 1M comparison for baseline x86-64 changed JazzyIndex by
-1.5% to +5.1%, slower on seven of nine distributions. RadixSpline slowed by up to
4.6%, so the library calls are not shown to be the cause. `-march=native` made no
consistent difference.

### Range functions

`equal_range`, `find_lower_bound` and `find_upper_bound` took about the same time as
their standard-library counterparts, as expected, since they call them. Median ratios
were 1.01-1.03; individual fixed-key cases ranged from 0.80 to 1.63.

Raw samples for every pass are in the
[x86 result artifact](benchmark-summary-2027-01-01-x86.json). All 274 tests passed on
this machine before timing.

## Measured scalar inlining results (2026-10-22)

`find` and its private `find_segment` helper now use the existing GCC/Clang
always-inline annotation pattern. Other compilers retain ordinary inline
definitions. Lookup algorithms, validation, and memory layout are unchanged.
The rejected `ilp_for` correction experiment added no production dependency.

On Apple Clang 21/M2, forcing either function inline alone gave smaller gains
than inlining both. Assembly of the actual timed callback shows that the combined
change removes both calls and lets the caller keep invariant index fields across
queries. This exposes the whole routing, prediction, and correction path to the
optimizer; the measurements do not isolate call overhead from other optimizations.

A separate final comparison against `e0e8765` covered nine distributions, original
and unique encodings, and 10K and 1M keys. All 36 pairs improved: median lookup time
fell 10.6–44.7%. At 1M uniquely encoded keys, reductions were 10.6–23.2%.
Each implementation ran seven randomized interleaved repetitions of at least
0.1 seconds; the largest sample coefficient of variation was 3.10%.

The separate competitor harness produced these fresh 1M-key scalar medians:

| Distribution | Jazzy S256 (ns) | Fastest tested RadixSpline | RadixSpline (ns) |
|---|---:|---|---:|
| Uniform | 11.06 | R12/E16 | 15.10 |
| Exponential | 10.62 | R12/E16 | 17.53 |
| Clustered | 32.16 | R18/E16 | 25.17 |
| Lognormal | 11.08 | R18/E16 | 18.32 |
| Zipf | 25.42 | R18/E16 | 26.26 |
| Mixed | 10.40 | R12/E16 | 17.62 |
| Quadratic | 28.64 | R18/E16 | 25.43 |
| ExtremePoly | 28.43 | R18/E16 | 25.56 |
| InversePoly | 32.55 | R18/E16 | 28.06 |

Jazzy leads five of nine distributions, with a small lead on Zipf. RadixSpline
still leads the other four. Compare times within each harness: different caller
shapes change the optimizations available after inlining. These remain
repeated-stream single-key API measurements, not dependent-query latency or
cold-cache measurements. The raw competitor run also contains 27 auxiliary batch
groups; the comparison above selects only the 63 scalar groups.

All baseline/selected pairs retain identical index and backing-array memory; the
index object remains 120 bytes. In the small profiling driver, the machine-code
section changed from 22,056 to 21,884 bytes, with the same 32 KiB text segment.
Inlining can change code size differently in other callers. RadixSpline memory
figures remain logical sizes rather than retained vector capacities.

Separate CPU Counters recordings compared the previous code, selected code, and
RadixSpline R18/E16 on Clustered/Unique with the same queries. After excluding
the first two seconds, all samples were complete and on Performance cores:

| Sustainable instruction bandwidth fraction | Previous | Selected | RadixSpline |
|---|---:|---:|---:|
| Discarded | 48.31% | 46.93% | 19.31% |
| Instruction delivery | 3.17% | 5.69% | 1.38% |
| Instruction processing | 23.62% | 24.11% | 60.49% |
| Useful | 24.89% | 23.27% | 18.82% |

These are cycle-weighted fractions, not branch-miss rates or wall-time shares.
They do not isolate a specific cause of the remaining gap. The lower discarded
fraction for RadixSpline motivates examining control flow next. The unprofiled
timings establish speed; the useful fraction alone does not rank the containers.

Validation passed 266 normal tests, 281 debug tests, and 266 tests under ASan,
UBSan, and float-cast-overflow instrumentation. The selected header SHA-256 is
`e869605319269048f73cb3257e5e461f37678bff6013cfc931762de1a59c75a0`.
Raw timing samples, memory checks, source hashes, and profile summaries are
retained in [the inlining result artifact](benchmark-summary-2026-10-22-inlining.json).
x86 measurements followed on [1 January 2027](#measured-x86-results-2027-01-01).

## Measured single-key correction results (2026-10-22)

This change improves `find(key)` after a model's exact-position probe misses.
For eligible nonuniform, duplicate-free unsigned identity keys, the bounded
correction search now shrinks its range by the same amount for either comparison
result. The prediction probe, final equality check, and recovery outside the
model window remain in place. Other key types and duplicate/uniform indexes keep
their existing correction search. `find_batch` is unchanged.

On Apple Clang 21/M2, both the previous correction loop and the selected loop use
conditional selects. The selected loop removes the comparison result from the
dependency chain that updates the remaining range length. Assembly inspection
confirmed this; the speed claims below come from timings, not hardware-counter
attribution.

The change adds no fields or allocations. The default index object remains
120 bytes. All measured baseline/production pairs retain the same index and
backing-array capacity as commit `0d8f247`.

The independent final comparison covers 36 fixtures: nine distributions,
original and unique encodings, and 10K and 1M keys. Its maximum coefficient of
variation was 1.63%. At one million uniquely encoded keys, median CPU
nanoseconds per lookup were:

| Distribution | Previous ns | New ns | Lookup time reduction |
|---|---:|---:|---:|
| Uniform | 12.32 | 12.26 | 0.5% |
| Exponential | 12.30 | 11.57 | 5.9% |
| Clustered | 34.85 | 34.15 | 2.0% |
| Lognormal | 13.14 | 12.00 | 8.7% |
| Zipf | 29.50 | 27.58 | 6.5% |
| Mixed | 11.57 | 11.28 | 2.4% |
| Quadratic | 32.47 | 30.58 | 5.8% |
| ExtremePoly | 33.40 | 30.83 | 7.7% |
| InversePoly | 37.37 | 35.10 | 6.1% |

At 10K keys the nonuniform unique cases improved by 1.9–7.1%, while Uniform
was 1.3% slower (0.14 ns). Original encodings were mostly close, with measurable
regressions for Exponential at 1M (6.23 to 6.43 ns) and Mixed at both 10K
(6.30 to 6.56 ns) and 1M (6.19 to 6.43 ns). These paths keep the previous
search algorithm; this run establishes the timing differences, not their cause.
The first screen had smaller differences on those fixtures. The selected change
therefore trades up to roughly 4% on these very short lookups for larger savings
on the unique-key correction workloads.

A separate final single-key competitor run compared default JazzyIndex against
all six RadixSpline configurations on the same 1M unique-key query streams.
The maximum CV across its 63 cases was 2.51%. Each RadixSpline column below uses
the configuration with the lowest measured median for that distribution:

| Distribution | Jazzy ns | RadixSpline ns | Jazzy total MB | RadixSpline total MB |
|---|---:|---:|---:|---:|
| Uniform | 12.68 | 15.09 | 8.017 | 8.015 |
| Exponential | 11.92 | 17.58 | 8.398 | 8.013 |
| Clustered | 34.59 | 25.17 | 9.028 | 9.000 |
| Lognormal | 12.42 | 18.22 | 8.468 | 8.014 |
| Zipf | 28.20 | 26.18 | 9.055 | 9.021 |
| Mixed | 11.59 | 17.64 | 8.393 | 8.012 |
| Quadratic | 31.09 | 25.55 | 8.934 | 9.029 |
| ExtremePoly | 31.33 | 25.43 | 9.011 | 9.043 |
| InversePoly | 35.24 | 27.74 | 9.011 | 9.043 |

JazzyIndex still wins four of nine scalar comparisons. RadixSpline leads the
other five; the closest remaining gap is Zipf, where JazzyIndex takes about
7.7% longer. The selected RadixSpline settings are R12/E16 for Uniform,
Exponential, Lognormal, and Mixed, and R18/E16 elsewhere. Close differences
between RadixSpline configurations should not be overinterpreted. Total MB
includes the 8 MB backing array; JazzyIndex reports retained allocation capacity
while RadixSpline reports logical size, which can omit spare capacity. These
figures exclude construction peaks and process RSS.

Four alternatives were screened. Narrowing correction to one side of the failed
probe produced small gains on some fixtures but regressed original Lognormal
by about 18% and unique Mixed by about 6%. A conventional conditional-select
lower-bound rewrite was effectively flat, and combining it with directional
correction retained regressions. Only the comparison-independent shrink loop
was selected. The screens and independent final comparison retain every raw
repetition in the [scalar results artifact](benchmark-summary-2026-10-22-scalar.json).

Validation passed 266/266 normal tests, 281/281 debug tests, and 266/266
ASan/UBSan/float-cast-overflow tests. The new regression compares every key and
gap across a million-value interval ending at `UINT64_MAX` against
`std::lower_bound`. Benchmark preflight also verifies stored keys and query
streams before timing. The methodology and hardware match the measurements
below: 262,144 queries, 90% target hits, seven randomized repetitions, and
0.1 seconds minimum per repetition, with builds/tests separated from timing.

## Measured small-bucket routing results (2026-10-22)

RadixSpline's small-range scan suggested a narrower optimization for JazzyIndex:
return the segment immediately when the directory identifies just one candidate,
and scan intervals of two to four candidates. Larger intervals retain binary
search. This applies to the existing unsigned, identity-key, duplicate-free
routing path; the selected segment still verifies the key and rejects gaps.

The change adds no index fields or allocations. Retained index storage and backing
array capacity are identical to commit `f74d418` on every measured fixture. The
default `uint64_t` index object remains 120 bytes.

Final measurements use the same M2, compiler, optimization flags, deterministic
query streams, and seven randomized repetitions described below. The broad
comparison covers 10K and 1M elements, all nine distributions, and both original
and uniquely encoded keys. The competitive comparison uses one million uniquely
encoded keys and now includes **RadixSpline Batch4**, with all four search bounds
computed before interleaving their exact corrections. Batch results are throughput
per query, not isolated lookup latency.

The initial broad run included noisy repetitions (up to 47% CV), so the entire
72-row comparison was repeated with the same settings. Both runs are preserved
separately in the summary. The confirmation run had at most 7.1% CV and measured
these scalar results at one million uniquely encoded keys:

| Distribution | Previous ns | New ns | Lookup time reduction |
|---|---:|---:|---:|
| Uniform | 12.50 | 12.58 | -0.6% |
| Exponential | 14.72 | 12.59 | 14.5% |
| Clustered | 39.55 | 36.39 | 8.0% |
| Lognormal | 15.21 | 13.33 | 12.4% |
| Zipf | 32.76 | 29.65 | 9.5% |
| Mixed | 14.14 | 11.86 | 16.1% |
| Quadratic | 37.18 | 33.82 | 9.0% |
| ExtremePoly | 38.16 | 33.82 | 11.4% |
| InversePoly | 40.89 | 37.64 | 8.0% |

The nonuniform unique fixtures improve by roughly 8–16%; Uniform is effectively
unchanged within run variation. The broad and competitor runs use different
executables and ran separately, so compare implementations within each table.

The competitive run measured the following median CPU nanoseconds per query.
JazzyIndex uses 256 initial segments. RadixSpline columns select the fastest
tested configuration independently from six scalar and two batch settings.

| Distribution | Jazzy scalar | RadixSpline scalar | Jazzy Batch4 | RadixSpline Batch4 |
|---|---:|---:|---:|---:|
| Uniform | 12.94 | 15.37 | 12.30 | 10.89 |
| Exponential | 12.74 | 17.92 | 12.98 | 11.37 |
| Clustered | 35.93 | 25.57 | 36.19 | 18.51 |
| Lognormal | 13.66 | 18.47 | 13.21 | 11.85 |
| Zipf | 30.38 | 26.84 | 26.84 | 23.89 |
| Mixed | 12.05 | 17.67 | 12.09 | 11.39 |
| Quadratic | 34.30 | 25.83 | 26.84 | 19.53 |
| ExtremePoly | 34.45 | 25.90 | 29.86 | 20.38 |
| InversePoly | 38.53 | 28.21 | 32.67 | 20.52 |

JazzyIndex wins four scalar comparisons; RadixSpline wins all nine batch
comparisons. The new optimization changes scalar routing only. The measured
batch results differ by distribution, and batching does not help every
distribution. Clustered is the largest measured batch gap here.
These are comparisons of the tested implementations, not upper bounds on what
either index can achieve with further tuning.

Both winning RadixSpline columns use R12/E16 for Uniform, Exponential, and Mixed,
and R18/E16 elsewhere. Their total reported storage, including the key array,
compares as follows (decimal MB):

| Distribution | JazzyIndex | Winning RadixSpline |
|---|---:|---:|
| Uniform | 8.017 | 8.015 |
| Exponential | 8.398 | 8.013 |
| Clustered | 9.028 | 9.000 |
| Lognormal | 8.468 | 8.860 |
| Zipf | 9.055 | 9.021 |
| Mixed | 8.393 | 8.012 |
| Quadratic | 8.934 | 9.029 |
| ExtremePoly | 9.011 | 9.043 |
| InversePoly | 9.011 | 9.043 |

JazzyIndex scalar also beats the tested PGM, binary search, tree set, and hash
set on all nine fixtures. The fastest PGM settings report 8.00–8.03 MB total;
the hash and tree sets retain 32 and 40 MB. PGM and RadixSpline report logical
storage that may omit spare capacity, while JazzyIndex counts allocated capacity.
These figures exclude peak construction memory and process RSS. The Zipf hash
result retains the encoding/collision limitation described above.

All seven samples, coefficients of variation, and memory counters are retained
in the [machine-readable summary](benchmark-summary-2026-10-22.json). Some
competitor cases had noticeable variation, including 12% CV for the winning
Clustered RadixSpline batch; close timing differences should not be treated as
conclusive.

All results are checked against exact lookup before timing. Normal tests passed
265/265, debug tests 280/280, and ASan/UBSan/float-cast-overflow tests 265/265.
New regressions cover high-origin gaps, the final unsigned bucket, and several
segment boundaries sharing one high-key bucket.

The experiment also tested packed routing keys, skipping the initial prediction
probe, cached endpoint checks, and cached spline slopes. None was promoted. The
packed-key variant added memory and was slower; cached endpoint checks did not
show a consistent benefit over the selected routing change. Noisy prediction and
spline runs were excluded from fine-grained comparisons. The retained change was
supported by separate routing and combined screens before final measurement.

## Measured routing and batch results (2026-10-20)

This earlier snapshot predates the small-bucket optimization and the RadixSpline
batch comparator. Its batch-versus-scalar comparisons do not establish a lead
over batched RadixSpline.

These measurements use an Apple M2 with 8 GiB RAM, macOS 27.0.1, Apple Clang
21.0.0, the Xcode 26.5 SDK, C++20, `-O3`, and `-DNDEBUG`. Each case uses
262,144 deterministic queries with a 90% target hit probability, seven randomly
interleaved repetitions, and a minimum 0.1-second timing interval. Numbers are
median CPU nanoseconds per query. Builds, tests, and profiling ran separately
from timing. CPU affinity was unavailable; the OS scheduled execution.

The changes add a logarithmic radix directory for eligible unsigned keys,
direct offsets for contiguous unique integers, and a four-query throughput API.
Model evaluation stays inline. Against commit `40e0e9c`, the scalar path improved
34 of 36 measured cases across nine distributions, original and uniquely encoded
keys, and 10K and 1M elements. The two regressions were noncontiguous uniform
keys: approximately 1% at 10K and 2% at 1M.

All repetition samples, medians, variation, and memory measurements are retained
in the [machine-readable summary](benchmark-summary-2026-10-20.json).

At one million elements, the original key distributions measured:

| Distribution | Previous scalar ns | New scalar ns | Lookup time reduction |
|---|---:|---:|---:|
| Uniform, contiguous | 8.00 | 3.41 | 57% |
| Exponential | 11.34 | 6.48 | 43% |
| Clustered | 58.14 | 35.95 | 38% |
| Lognormal | 14.89 | 8.53 | 43% |
| Zipf | 36.44 | 20.18 | 45% |
| Mixed | 10.59 | 6.40 | 40% |
| Quadratic | 39.27 | 14.95 | 62% |
| ExtremePoly | 40.86 | 16.71 | 59% |
| InversePoly | 39.85 | 20.85 | 48% |

### Comparison with other containers

The table below uses one million **uniquely encoded** keys and identical query
streams. JazzyIndex uses the default 256 initial segments. PGM and RadixSpline
columns show their fastest tested configuration for each distribution, chosen
from all three PGM settings and all six RadixSpline settings. Batch4 reports
throughput per query, not the latency of an isolated lookup. Standard containers
answer membership; sorted-array implementations return an exact position.

| Distribution | Jazzy scalar | Jazzy Batch4 / query | Best PGM | Best RadixSpline | Binary search | Hash set | Tree set |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 12.78 | 12.07 | 18.92 | 15.24 | 53.08 | 14.60 | 153.28 |
| Exponential | 14.75 | 12.56 | 30.32 | 17.60 | 50.42 | 30.78 | 177.59 |
| Clustered | 40.07 | 35.89 | 42.58 | 25.23 | 53.10 | 47.00 | 152.90 |
| Lognormal | 15.28 | 12.93 | 30.74 | 18.35 | 51.24 | 45.21 | 192.26 |
| Zipf | 33.31 | 26.71 | 43.15 | 26.47 | 52.86 | 311.70 | 162.57 |
| Mixed | 13.92 | 11.90 | 29.27 | 17.71 | 50.77 | 25.15 | 185.64 |
| Quadratic | 37.44 | 26.03 | 47.46 | 25.41 | 52.54 | 39.98 | 152.74 |
| ExtremePoly | 38.02 | 29.29 | 44.63 | 25.35 | 53.15 | 100.35 | 155.85 |
| InversePoly | 40.45 | 32.01 | 48.36 | 27.79 | 53.00 | 160.72 | 152.23 |

PGM's winner is E16 except for Clustered, where E256 wins. RadixSpline's winner
is R12/E16 for Uniform, Exponential, and Mixed, and R18/E16 elsewhere.
JazzyIndex scalar measured faster than PGM, binary search, and both standard
containers on all nine fixtures, and faster than RadixSpline on four. RadixSpline
retains a substantial Clustered lead. Batch4 reduces JazzyIndex time per query by
approximately 6–30%, bringing Zipf and Quadratic within about 1% and 2.5% of
RadixSpline respectively; those close results do not establish a win.

Counting the backing array, default JazzyIndex retains 8.02–9.05 MB here, the
winning PGM settings 8.00–8.03 MB, and the winning RadixSpline settings
8.01–9.04 MB. The hash set retains 32.00 MB and the tree set 40.00 MB.
PGM and RadixSpline figures use upstream logical size reports; JazzyIndex and
the standard containers count allocated capacity. These are retained storage
figures, not peak construction memory or process RSS. The uniquely encoded Zipf
fixture causes hash collisions on this libc++ implementation; its hash timing
does not establish general superiority over hashing.

Batching is optional. In a separate scalar-versus-batch run on original,
duplicate-heavy Zipf keys, Batch4 was about 7% slower per query (21.10 versus
19.77 ns). It should be selected using representative measurements.

Reproduce the competitive lookup run with:

```bash
./build/benchmark_competitors --full-benchmarks \
  --benchmark_filter='^(Lookup|Membership)/.*/N1000000/RandomMixed$' \
  --benchmark_min_time=0.1s --benchmark_repetitions=7 \
  --benchmark_enable_random_interleaving=true \
  --benchmark_display_aggregates_only=true \
  --benchmark_out=competitors.json --benchmark_out_format=json
```

### Hardware-counter evidence

Instruments CPU Counters profiled the scalar lookup loop on one million uniquely
encoded Clustered keys. Both profiles exclude the first two seconds and aggregate
main-thread samples weighted by cycle count.

| Fraction of sustainable instruction bandwidth | Previous | New |
|---|---:|---:|
| Discarded | 57.09% | 36.67% |
| Instruction delivery | 22.67% | 2.46% |
| Instruction processing | 1.34% | 37.60% |
| Useful | 18.90% | 23.26% |

These categories are **not branch-miss rates or wall-time shares**. The new
profile contains 23,201 complete samples; one Efficiency-core sample with a
missing delivery counter was excluded as a whole. The changed balance supports
investigating local search and dependent loads next, particularly on Clustered
data where RadixSpline still leads. The timing results, rather than these
fractions alone, establish the lookup improvement.

Larger flat directories, prefetching, and more aggressive segment refinement were
also tried. They did not provide enough consistent speed benefit for their memory
or complexity costs. The retained batch API exposes independent lookups so the
processor can overlap their work without adding persistent index memory.

These are repeated-stream lookup measurements on synthetic fixtures, not a
cold-cache test or a guarantee for other hardware. The unique-key encoding used
by the competitive suite changes spacing and duplicates, so its timings must
be compared within that suite.

## Benchmark Setup

### Test Distributions

1. **Uniform** - Evenly spaced values (ideal case)
2. **Exponential** - Exponential decay distribution
3. **Clustered** - 5 Gaussian clusters
4. **Lognormal** - Log-normal distribution (realistic workload)
5. **Zipf** - Power-law distribution (web traffic, word frequencies)
6. **Mixed** - 50% exponential + 50% clustered
7. **Quadratic** - S-curve using tanh (smooth sigmoid)
8. **ExtremePoly** - x⁵ polynomial (explosive end curvature)
9. **InversePoly** - 1-(1-x)⁵ (steep start curvature)

### Query Scenarios

Each distribution is tested with 4 query patterns:
- **FoundMiddle (`--` dashed):** Search for value at middle position
- **FoundEnd (`:` dotted):** Search for value at end position
- **NotFound (`-.` dash-dot):** Search for value not in dataset
- **RandomMixed:** A deterministic rotation of 90% hits and 10% interior/out-of-range misses

### Segment Counts Tested

10 configurations: **1, 2, 4, 8, 16, 32, 64, 128, 256, 512**

For clarity, performance plots are split into three groups:

## Performance by Segment Group

### Low Segment Counts (1, 2, 4, 8)

![Low Segments Performance](images/benchmarks/jazzy_benchmarks_low.png)

**Characteristics:**
- Fewer segments = less memory overhead
- Larger error bounds per segment
- More queries fall back to exponential search
- **Best for:** Very small datasets (< 1K elements) or memory-constrained systems

**Key Observations:**
- Segment count 1 (purple) has the broadest fallback search window and is mainly useful for tiny datasets
- Segments 4-8 show reasonable performance for simple distributions (Uniform, Exponential)
- Complex distributions (Zipf, Lognormal) struggle with low segment counts

---

### Medium Segment Counts (16, 32, 64, 128)

![Medium Segments Performance](images/benchmarks/jazzy_benchmarks_medium.png)

**Characteristics:**
- **Sweet spot** for most workloads
- Good balance of accuracy vs. overhead
- Beats `std::lower_bound` (black X line) on mixed queries at 10K elements, but not at 100
- Quadratic models provide measurable benefits

**Key Observations:**
- **Segments 64-128** are often a useful low-overhead range; the API default remains 256
- With one repeated key, binary search still wins some cases at 100 elements, but almost none at 10K
- NotFound queries (dash-dot lines) often perform best due to early termination
- Uniform distribution shows minimal difference between segment counts (already optimal)

For speedups over binary search, use the [x86 tables](#measured-x86-results-2027-01-01). These
plots cycle through at most 1,024 queries, which understates the cost of binary search.

---

### High Segment Counts (256, 512)

![High Segments Performance](images/benchmarks/jazzy_benchmarks_high.png)

**Characteristics:**
- Very tight error bounds
- Minimal exponential search iterations
- Higher memory cost
- Segment lookup overhead becomes noticeable

**Key Observations:**
- **Segments 256 (green)** vs **512 (red):** Marginal gains, not worth 2x memory for most cases
- For datasets > 10K elements, high segment counts become more attractive
- Diminishing returns: 512 segments rarely beats 256 significantly

---

## Distribution Analysis

### Uniform Distribution
- **Best Case for JazzyIndex**
- Perfect linear fit, minimal error bounds
- All segment counts perform well
- Uses arithmetic segment selection and a small local verification search in the common case

**Recommendation:** Use any segment count 32+

---

### Exponential Distribution
- **Excellent Fit**
- Faster than binary search by 5.5x at 10K and 8.8x at 1M (x86)
- Quadratic models selected for steep initial curve
- Performance improves with segment count

**Recommendation:** Segments 64-128 for best results

---

### Clustered Distribution
- **Moderate Challenge**
- 5 distinct value clusters create discontinuities
- Linear models within clusters, larger errors at boundaries
- Faster than binary search by 2.4x at 10K and 3.5x at 1M (x86)

**Recommendation:** Segments 128-256 to handle cluster boundaries

---

### Lognormal Distribution
- **Realistic Workload**
- Common in real-world systems (file sizes, response times)
- Faster than binary search by 5.1x at 10K and 8.7x at 1M (x86)
- Quadratic models help with right tail

**Recommendation:** Segments 64-128

---

### Zipf Distribution
- **Heavy-Tailed Challenge**
- Power-law distribution (α=1.2) common in web traffic
- Steep initial curve, long tail
- Faster than binary search by 2.5x at 10K and 4.4x at 1M (x86)

**Recommendation:** Segments 128-256 for optimal performance

---

### Mixed Distribution
- **Complex Hybrid**
- Combines exponential decay + clustered regions
- Tests adaptability of model selection
- Faster than binary search by 5.4x at 10K and 9.1x at 1M (x86)

**Recommendation:** Segments 128-256

---

### Quadratic (S-Curve)
- **Designed for Quadratic Models**
- Smooth sigmoid curve using `tanh`
- Nearly 100% quadratic model selection at low segment counts
- Faster than binary search by 2.6x at 10K and 4.3x at 1M (x86)

**Recommendation:** Segments 64-128 (higher counts force more linear models)

---

### ExtremePoly (x⁵)
- **Explosive End Curve**
- Flat beginning, extreme curvature at end
- High segment counts needed to handle right side
- Quadratic models essential

**Recommendation:** Segments 128-256

---

### InversePoly (1-(1-x)⁵)
- **Steep Start Curve**
- Mirror of ExtremePoly
- Quadratic models at beginning, linear at end
- Similar performance characteristics

**Recommendation:** Segments 128-256

---

## Segment Count Selection Guide

| Dataset Size | Memory Priority | Latency Priority | Recommended Segments |
|--------------|----------------|------------------|---------------------|
| < 1K         | High           | Low              | 32-64               |
| 1K - 10K     | High           | Low              | 64-128              |
| 1K - 10K     | Low            | High             | 128-256             |
| 10K - 100K   | High           | Low              | 128-256             |
| 10K - 100K   | Low            | High             | 256-512             |
| 100K - 1M    | High           | Low              | 256-512             |
| 100K - 1M    | Low            | High             | 512-2048            |
| > 1M         | -              | -                | 512-2048            |

### Rule of Thumb

**Default:** Use **256 segments** unless you have specific constraints.

- **Reduce** to 64-128 if memory is tight
- **Increase** to 512-1024 for latency-critical applications with large datasets
- **Minimize** to 32 for tiny datasets (< 500 elements)

### Memory Footprint

Use `sizeof(index) + index.size_in_bytes()` for retained index storage, then add
the backing array's allocated capacity. The template segment count is an initial
split: refinement can increase the count, and vector capacity can exceed it.
On this build, a `uint64_t` segment occupies 64 bytes and the default index object
occupies 128 bytes.

Eligible nonuniform unsigned indexes also retain a routing directory whose size
depends on key span. It uses at most 1,703,940 bytes for the full `uint64_t` span.
Fresh uniform indexes and indexes using custom comparators or extractors allocate
no directory. `find_batch<4>` adds 256 bytes of lane state on this target's stack,
plus its input/output arrays; it adds no persistent index storage.

For the measured one-million-key original fixtures, total retained index storage
ranges from 16,504 to 402,460 bytes, plus the 8,000,000-byte backing array.
Unique encoding widens the key span: those indexes use 16,504 to 1,054,860 bytes
plus the same backing array. This is a deliberate speed-for-memory tradeoff.
At 10K uniquely encoded keys, index storage reaches 491,328 bytes for an
80,000-byte array, compared with 16,472 bytes before this change.

Directory construction also adds a duplicate scan and table initialization to
eligible builds. Lookup gains do not imply faster construction.

---

## Range Function Benchmarks

JazzyIndex supports `equal_range`, `find_lower_bound`, and `find_upper_bound`. The current implementations use the corresponding standard-library algorithms over the complete indexed range, providing O(log N) bounds and STL-equivalent behavior.

### Range Functions Tested

- **`equal_range(value)`** - Returns `[lower, upper)` pair for all elements equal to value
- **`find_lower_bound(value)`** - Returns pointer to first element ≥ value
- **`find_upper_bound(value)`** - Returns pointer to first element > value

### Benchmark Coverage

Range function benchmarks test the same distributions and scenarios as the main benchmarks:
- **Distributions:** All 9 distributions (Uniform, Exponential, Clustered, etc.)
- **Segment counts:** All 10 counts (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
- **Scenarios:** FoundMiddle, FoundEnd, NotFound
- **Dataset sizes:** 100, 1,000, 10,000 elements

This results in **2,673 total benchmark cases** (compared to 891 for the main `find()` benchmarks).

### Running Range Benchmarks

```bash
# Build the range benchmark executable
cmake --build build --target benchmark_range_functions

# Run with multithreading (4 threads per benchmark)
./build/benchmark_range_functions \
  --benchmark_format=json \
  --benchmark_out=build/jazzy_range_benchmarks.json \
  --benchmark_threads=4

# Generate separate plots for each function
./scripts/plot_range_benchmarks.sh build/jazzy_range_benchmarks.json
```

**Output:**
- `docs/images/benchmarks/jazzy_equalrange_benchmarks_{low,medium,high}.png`
- `docs/images/benchmarks/jazzy_lowerbound_benchmarks_{low,medium,high}.png`
- `docs/images/benchmarks/jazzy_upperbound_benchmarks_{low,medium,high}.png`

Learned acceleration is deferred until representative profiles justify the extra search logic. See [DEFERRED_WORK.md](DEFERRED_WORK.md#2-learned-acceleration-for-range-queries) for its entry criteria and correctness requirements.

---

## Running Benchmarks

### Quick Benchmark (up to 10K elements)
```bash
cmake --build build --target plot_benchmarks
```

Generates:
- `build/jazzy_benchmarks.json` (raw data)
- `docs/images/benchmarks/jazzy_benchmarks_low.png`
- `docs/images/benchmarks/jazzy_benchmarks_medium.png`
- `docs/images/benchmarks/jazzy_benchmarks_high.png`

### Full Benchmark (up to 1M elements)
```bash
cmake --build build --target plot_benchmarks_full
```

⚠️ **Warning:** Full benchmarks take 15-30 minutes to run.

### Custom Benchmark
```bash
# Run specific distributions
./build/jazzy_index_benchmarks --benchmark_filter="Zipf"

# Run specific segment counts
./build/jazzy_index_benchmarks --benchmark_filter="S64"

# JSON output
./build/jazzy_index_benchmarks \
    --benchmark_format=json \
    --benchmark_out=results.json
```

### Generate Documentation Plots
```bash
./scripts/generate_docs_plots.sh
```

This script:
1. Runs performance benchmarks
2. Generates all three segment group plots
3. Creates index structure visualizations
4. Copies everything to `docs/images/` for commit

---

## Key Takeaways

1. JazzyIndex beat `std::lower_bound` on all nine distributions at 10K and 1M keys on x86, but not at 100 elements. Hash sets and batched RadixSpline lookups are often faster.
2. Segment count is workload-dependent and should be selected with representative measurements.
3. Curved distributions can benefit from quadratic models.
4. Randomized hit/miss queries should accompany fixed-position cases in new reports.
5. Segment count trades index memory for narrower local searches.

**Next Steps:**
- See [VISUALIZATIONS.md](VISUALIZATIONS.md) to understand how model selection works
- See [MODEL_SELECTION.md](MODEL_SELECTION.md) for mathematical details
- See [README.md](../README.md) for usage guide and API documentation
