# Lazy distribution shapes validation

Initial acceptance revision `3e10dbcb79d9e4bbbe1836df79dd26bd648fdf68`.
Current acceptance revision `992c3331dc831f5209681f1305264e3c20896747`.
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

The full acceptance matrix on `992c3331` is in progress. The sections below
identify the revision for each completed comparison.

Lint, formatting, header, and type checks passed on both Python versions.
The README's 30 doctests also passed on `9c0ff023`. All 548 Sphinx doctests
passed on that revision. Sphinx returned a warning for a short underline
in the new extension section. `5b521cb1` corrected the heading.

## Focused results

The table records the six frozen runs on `3e10dbcb`.

| Python | JAX | Standard | Tracer-leak checking |
| --- | --- | ---: | ---: |
| 3.11.12 | 0.7.0 | 192 passed | 192 passed |
| 3.14.2 | 0.10.2 | 192 passed | 192 passed |
| 3.11.12 | 0.10.2 | 192 passed | 192 passed |

These tests exercise leading-axis factories and compatible object slicing,
scan outputs and carries, KL values and gradients, seeded expansion sampling,
custom subclasses, caches and pickle round trips. Integration cases cover
plates, reparameterization, scan log joints, enumeration, analytic ELBOs,
Predictive, SVI, and NUTS.

The minimum-JAX verification on `9c0ff023` passed 193 tests with and without
tracer-leak checking. The Python 3.11 standard run on `5b521cb1` passed all
194 focused tests.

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
and `3e10dbcb`. They produced 838 passes and 454 skips upstream, and 844 passes
and 454 skips on the implementation revision. The six additional passes
are catalog cases included by the x64 selector on the patch. Comparing test
identities found no new failures, skips, or changed skip reasons in these jobs.

The CI-gated runs reproduce the implicit `CI` environment variable
documented by [GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/variables#default-environment-variables).
The local tracer command was also run with that flag absent. It produced
the same six failures on both revisions. Four chain-inside-JIT cases reported
generator-held JAX tracers, and two parallel smoke cases raised the existing
warning for requesting two devices in a one-device process. The CI-gated
command passed six tests and skipped twelve on both revisions.

The full Python 3.14 executable-example shard passed on upstream and
`3e10dbcb`, with 45 passes and the same four skips on each. Both used the
noninteractive Matplotlib backend because the toy mixture example opens a
plot window with the macOS default backend. An earlier attempt blocked on
that window before the headless rerun.

The full MCMC shard passed with ordinary and typed keys on both Python
versions and both revisions. Each of the eight jobs reported 145 passes
and 37 skips. The test identities and skip reasons matched.

The contrib shard reported 563 passes, 66 skips, and four expected
failures on each revision and both Python versions. Test identities,
skip reasons, and expected-failure reasons matched.

The rest of the inference shard reported 812 passes and five skips in
each of the four runs. All 817 test identities and the skip reasons matched
between upstream and the implementation on both Python versions.

## Performance

The comparison below uses `3e10dbcb`. The shape probe measured process CPU
time per pair of reads of `batch_shape` and `event_shape`. The numbers are the
best of seven runs of 5,000 pairs after warm-up.

| Distribution | Upstream (µs) | Implementation (µs) |
| --- | ---: | ---: |
| Scalar Normal | 0.073 | 0.639 |
| Broadcast Normal | 0.075 | 1.372 |
| MultivariateNormal | 0.077 | 1.596 |
| Expanded Independent | 0.076 | 3.308 |
| Nested transformed and masked distribution | 0.109 | 18.193 |

The overhead comes from reading parameter metadata, checking broadcast
compatibility, and traversing wrappers. Each probe compared the distribution's
attributes and array shapes before and after the reads. All snapshots matched.
The nested constructor stores two singleton affine parameters that were Python
scalars upstream. Array element counts showed no materialized batch copies in
the measured distributions.

The repository harness ran 20 distribution benchmarks in two interleaved
rounds per revision, one benchmark process at a time. Selected warm timings
are below. The two compiled rows use synchronized execution. The trace-only
case uses a fresh function on each call and includes no lowering or compilation.

| Measurement | Upstream | Implementation |
| --- | ---: | ---: |
| Eager Normal construction and shape reads, 1,000 iterations | 49.7 ms | 54.7 ms |
| Eager transformed density, 100 calls | 15.7 ms | 19.2 ms |
| Trace 20 Normal/MVN/transformed groups | 39.8 ms | 42.0 ms |
| Compiled Normal density | 509 µs | 486 µs |
| Compiled Gamma density | 1.1 ms | 1.6 ms |

The harness flagged no compile-time change above its threshold. The shape
read loops and the eager transformed density were slower in both comparisons.
Several compiled measurements were noisy across rounds. The five flagged
compiled operations produced identical location-free StableHLO on both
revisions: Gamma density and sampling, LKJCholesky sampling, the
stick-breaking transform, and StudentT density. An isolated Gamma density
rerun on the previous patch revision measured warm times between 1.0 and
1.2 ms on both sides. The raw comparison for `3e10dbcb` remains available
with the other artifacts.

## Acceptance artifacts

The local run directory is `/tmp/numpyro-lazy-validation`. It contains
`matrix-plan-ci.json`, the three dependency freezes, execution logs, and JUnit
XML under `runs/{baseline,head}`. Use `acceptance_ci.py` for the CI-gated
selection. The comparison script checks the recorded revisions, test
selections, and runtime settings before comparing common test identities.
