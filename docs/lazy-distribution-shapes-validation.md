# Lazy distribution shapes validation

Initial acceptance revision `3e10dbcb79d9e4bbbe1836df79dd26bd648fdf68`.
Tested acceptance revision `992c3331dc831f5209681f1305264e3c20896747`.
Upstream comparison revision `fc7691c7c39f72d45b20374dfc1f2cabc68df0a7`
from `origin/master`. The frozen test runs used source archives from the
recorded revisions.

The original failure comes from a mismatch between PyTree data and auxiliary
metadata. JAX stacks the parameter leaves from each factory call. The old
`batch_shape` tuple came from an individual call and survived stacking, so
operations that used both the tuple and the stacked leaves could broadcast
incorrectly. Expanding a mapped distribution could even silently associate KL
values with the wrong axis when the axis sizes happened to match.

Both revisions used the same dependency environment for each Python version.
The main environments were Python 3.11.12 and 3.14.2 with JAX and jaxlib 0.10.2.
The minimum environment was Python 3.11.12 with JAX and jaxlib 0.7.0.
Tests ran on macOS arm64 with the CPU backend. The acceptance runner records
effective JAX flags, device count, package versions, test commands, and source
hashes beside each JUnit result.

The first set of parallel CI shards was interrupted after it put pressure on
system memory. Subsequent runs used one pytest process at a time. The partial
JUnit results are retained as interrupted attempts.

The first broad modeling run exposed two support-validation regressions in
`3e10dbcb`. Three representative distribution families gave 33 passes
upstream and 33 failures on the patch. Reducing event axes with JAX turned
concrete NumPy support masks into tracers and suppressed validation warnings.
Constructing a constant lower bound with JAX in RightTruncatedGamma also
caused a tracer conversion error on a concrete observation. `9c0ff023`
preserves the array type during the reduction and derives the truncated
support from its upper bound. The Python 3.11 constraint selection on the
updated source had 721 passes, 171 skips, and nine non-strict xpasses,
including a new mapped support regression test.

The preflight of the remaining 4,195 modeling cases on `9c0ff023` found
one additional regression. Delta rejected a NumPy string sample that it
previously returned unchanged. `6b546dfc` returns an already correctly shaped
sample directly, while broadcasting when the log-density parameter adds batch
axes. The handler regression passed upstream and after this fix. The preflight
results remain separate from the full acceptance run.

The full Python 3.11 modeling run on `5b521cb1` finished with 12,760 passes,
5,323 skips, 55 xfails, 95 xpasses, and one failure in a catalog assertion.
The assertion expected a `.shape` attribute on Delta's Python scalar sample.
`992c3331` changes the assertion to `jnp.shape` and leaves the implementation
identical. All three Delta cases in that catalog passed with this correction.

All 64 planned jobs passed on the frozen revisions, including 29 matched
pairs and six focused patch runs. Comparing JUnit records found no new failures,
no removed tests, and two explicit catalog skips per Python version.

Lint, formatting, header, and type checks passed on both Python versions.
The strict Sphinx build passed all 548 doctests with the final extension
documentation and the code from `992c3331`. All 30 README doctests passed.

## Focused results

The table records the six frozen runs on `992c3331`.

| Python | JAX | Standard | Tracer-leak checking |
| --- | --- | ---: | ---: |
| 3.11.12 | 0.7.0 | 194 passed | 194 passed |
| 3.14.2 | 0.10.2 | 194 passed | 194 passed |
| 3.11.12 | 0.10.2 | 194 passed | 194 passed |

These tests exercise leading-axis factories and compatible object slicing,
scan outputs and carries, KL values and gradients, seeded expansion sampling,
custom subclasses, caches and pickle round trips. Integration cases cover
plates, reparameterization, scan log joints, enumeration, analytic ELBOs,
Predictive, SVI, and NUTS.

On JAX 0.7.0 the acceptance tests initially exposed five failures with two
causes. The hurdle density called a JAX helper unavailable at that version.
The triangular solver required matching batch dimensions in situations where
NumPyro passed broadcastable dimensions. Both reproduced on upstream. The
final revision uses NumPyro's existing stable log-complement calculation and
vectorizes the triangular solve over broadcast axes when needed.

The broader Python 3.11 catalog check on `7b2947a8` returned 382 passes, two
explicit skips, and three expected failures. Its upstream run returned 303
passes and three unexpected passes. The skips replace silent returns for a
parameter-free `ImproperUniform` fixture and a legacy sparse CAR fixture whose
CSR matrix is held in static metadata. The focused suite covers a real mapped
sparse CAR separately.

Rerunning the marked copula cases with `--runxfail` exposed a covariance adapter
that forwarded axis `0` but dropped other axes. All three cases passed after
the adapter fix on both JAX versions. The final revision also checks the
numerical effects of selecting a nonleading covariance or Cholesky axis.

The MACE annotation example exposed an integration regression in
`856bf59c`. Expansion used a JAX reshape on literal `DiscreteUniform`
bounds inside JIT, making them unavailable to enumeration. The fix uses
the existing type-aware reshape helper to keep concrete host values
concrete. The actual MACE example and new DiscreteUniform and binomial
regressions passed with the fix.

## Matched CI variants

The 18 paired x64, two-device, and tracer-leak jobs completed on upstream
and `992c3331`. They produced 838 passes, 450 skips, and four expected failures
upstream, and 844 passes, 450 skips, and four expected failures on the patch.
The six additional passes are catalog cases included by the x64 selector.
Comparing test identities found no new failures, skips, or changed skip or
expected-failure reasons in these jobs.

The CI-gated runs reproduce the implicit `CI` environment variable
documented by [GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/variables#default-environment-variables).
An earlier local tracer run without that flag produced the same six failures
on upstream and `856bf59c`. Four chain-inside-JIT cases reported generator-held
JAX tracers, and two parallel smoke cases raised the existing warning for
requesting two devices in a one-device process. The CI-gated command passed
six tests and skipped twelve on upstream and `992c3331`.

The full Python 3.14 executable-example shard passed on upstream and
`992c3331`, with 45 passes and the same four skips on each. Both used the
noninteractive Matplotlib backend because the toy mixture example opens a
plot window with the macOS default backend. During the first final run, HSGP
could not resolve the host serving its public CSV. The isolated command
reproduced the same DNS error on both revisions inside the sandbox. Both
full shards were rerun serially with network access, including successful
HSGP and MACE annotation examples.

The full MCMC shard passed with ordinary and typed keys on both Python
versions and both frozen revisions. Each of the eight jobs reported 145
passes and 37 skips. The test identities and skip reasons matched.

The contrib shard reported 563 passes, 66 skips, and four expected
failures on each revision and both Python versions. Test identities,
skip reasons, and expected-failure reasons matched.

The rest of the inference shard reported 812 passes and five skips in
each of the four runs. All 817 test identities and the skip reasons matched
between upstream and the implementation on both Python versions.

## Full modeling

All four modeling jobs completed on upstream and `992c3331`. The results
matched across Python 3.11 and 3.14.

| Source | Passes | Skips | Xfails | Xpasses |
| --- | ---: | ---: | ---: | ---: |
| Upstream, per Python version | 12,487 | 5,321 | 55 | 95 |
| Patch, per Python version | 12,761 | 5,323 | 55 | 95 |

Each comparison found 17,958 shared test identities, 276 additional patch
tests, and zero removed identities or new failures. The two explicit catalog
skips for the parameter-free `ImproperUniform` fixture and the legacy sparse
CAR fixture were the only status changes. Both replaced upstream early
returns that pytest counted as passes.

## Performance

The comparison uses upstream and `992c3331` on Python 3.11.12 with JAX 0.10.2.
The shape probe measured process CPU time per pair of reads of `batch_shape`
and `event_shape`. The table shows the best of 14 repeats of 5,000 pairs
across two rounds after warm-up.

| Distribution | Upstream (µs) | Implementation (µs) |
| --- | ---: | ---: |
| Scalar Normal | 0.071 | 0.555 |
| Broadcast Normal | 0.069 | 1.086 |
| MultivariateNormal | 0.068 | 1.243 |
| Expanded Independent | 0.071 | 2.629 |
| Nested transformed and masked distribution | 0.071 | 14.331 |

The overhead comes from reading parameter metadata, checking broadcast
compatibility, and traversing wrappers. Distribution attributes and array
shapes matched before and after the reads. The nested wrapper grew from 16
to 18 stored array elements because it represents two Python affine scalars
as singleton arrays. The stored parameter arrays retained singleton broadcast
axes in the measured objects.

The repository harness ran 20 distribution benchmarks in two interleaved
rounds per revision, one benchmark process at a time. Eager and trace-only
timings are the medians of the two round medians. Compiled execution uses the
fastest synchronized warm call. The trace-only case traces a fresh function
for each group of Normal, MVN, and transformed distributions.

| Measurement | Upstream | Implementation |
| --- | ---: | ---: |
| Eager Normal construction and shape reads | 42.42 µs | 45.61 µs |
| Eager transformed density | 141.39 µs | 156.72 µs |
| Trace one Normal/MVN/transformed group | 1.714 ms | 1.808 ms |
| Compiled Normal density | 463 µs | 457 µs |
| Compiled Gamma density | 1.1 ms | 1.1 ms |

The harness flagged four slower workloads, comprising both shape-read loops,
eager Normal construction, and eager transformed density. Compilation time
and synchronized execution of compiled workloads stayed within the harness
thresholds. Fourteen of the 15 compiled cases produced identical location-free
StableHLO. The remaining case, truncated Normal density, contains a finite-value
mask on the patch. The inner Normal retains its default validation setting.
The upstream wrapper lost that setting in its PyTree round trip, which a direct
probe confirmed by comparing the inner distribution's validation flags.

## Acceptance artifacts

The local run directory is `/tmp/numpyro-lazy-validation`. It contains
`matrix-plan-992c3331.json`, the three dependency freezes, execution logs, and
JUnit XML under `runs/{baseline,head}`. `comparison-complete-992c3331.md`
records all paired results and status differences. The comparison script
checks revisions, test selections, and runtime settings before matching
common test identities. `performance-992c3331/` contains raw benchmark
rounds, shape probes, comparison tables, and StableHLO files and diffs.
