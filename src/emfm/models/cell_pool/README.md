# Experimental finite-cell-pool EM

This is an independently derived research prototype, not a confirmed novel
method or a model for a conventional single large bulk library.

The biological question is whether many random small pools of a **known number
of cells** retain information about cell abundance versus RNA output that a
mean RNA mixture discards. Reads within one pool share a latent cell count.

For pool b, N_b ~ Multinomial(m_b,p). Conditional gene probabilities are
Phi (N_b * a) / sum(N_b * a). Phi has normalized reference columns; a is a
type-specific effective RNA yield shared across pools within one experiment.
This effective yield may include cell-type-specific capture efficiency. It is
not automatically an absolute biological RNA content measurement.

`CellPoolSettings` makes the observation layer, cell-count prior and RNA-yield
learning independent choices. An `unrestricted` count prior learns omega(N)
instead of assuming iid cell sampling; currently this requires a common known
pool size. Cell frequencies are then E_omega[N]/m. This can represent clumping
within pools but does not correct preferential inclusion of certain pools.
`learn_rna_yields=False` keeps the supplied initial yields fixed.
`observation_model="mean_only"` calls the pre-existing `count_mixture` EM with
fixed yields, without changing that implementation or its defaults. This mean
control assumes a common RNA mixture across libraries; its returned cellular
fractions rely on its prescribed yield conversion. It does not infer yields.

The versioned five-variant matrix is
[`configs/cell-pool-hypotheses-v1.json`](../../../../configs/cell-pool-hypotheses-v1.json).
All fits retain their settings. Uncertain occupancy, variable reference states,
unknown cell-specific yield laws, overdispersed reads, correlated pools, donor-specific
parameters, RNA-dependent depth and yield-selected library inclusion are
registered alternatives, with explicit `NotImplementedError` until implemented
and validated. A registered alternative is not an available scientific result.

The v1 manifest retains its original development-stage alternatives. The
extension in [`cell-pool-heterogeneity-v1.json`](../../../../configs/cell-pool-heterogeneity-v1.json)
adds an explicitly calibrated `rna_yield_variation="cell_specific"` branch;
the unchanged default remains `shared`. It requires `DiscreteCellLoads` with a
positive, mean-one load distribution for every type. The latent variables now
count cells in each type/load class. Type abundances use expected cell numbers;
mean yields are tied across a type's load classes. The conditional load law is
assumed independent across cells and is supplied, not learned. Unknown load
calibration remains unsupported. With one load value of one, the extension
reduces to the shared-yield branch. Existing reference, occupancy and selection
assumptions still apply.

`two_cell_fourth_moments` is a separate optional diagnostic. Under the model,
U_kkkl/M_kl - (T_kkl/M_kl)^2 is a pair-weighted variance of RNA shares: zero
under a deterministic share and positive under varying shares. It reports raw
values without clipping or a p-value. Other model errors can cause a signal.
Three-read observations can match a wrong shared-yield model exactly, so a good
likelihood or three-moment fit alone cannot validate the shared-yield assumption.

`calibrated_pair_starts` optionally derives two-type/two-cell initial values by
solving the calibration-implied moment equation. The finite sign-change scan
does not certify all roots or uniqueness. `fit_calibrated_pair_from_moments`
retains every candidate fit and uses only analyzed-data likelihood for selection.
If materially different candidates have equivalent likelihood, it returns
`selected_fit=None` with an ambiguity flag. No silent uniform fallback is used;
an additional uniform start requires explicit `include_uniform=True`.
The original uniform/default EM branches remain available.

The separate `two_cell_read_moments` / `recover_two_cell_parameters` entry points
are opt-in diagnostics and never change or filter the EM fit. They use distinct
reads, rather than raw within-library powers, to estimate first through third
moments after a reference left inverse. For two-cell pools, pair moments identify
mixed-pair RNA shares and count probabilities. Graph log-ratio cycles provide
necessary consistency checks for shared yields. A disconnected graph can leave
cross-component yields unidentified even when cell frequencies are recovered.
Noisy moment estimates may be infeasible; raw values and explicit violations are
returned, without clipping or claiming frequentist guarantees. Passing these
checks is not a complete finite-sample model-validity certificate. Reference
condition number is reported because inverse-reference noise is amplified.

Two latent layers are used: pool cell numbers N and read origins Z. The E step
enumerates finite cell-count states and accumulates expected cells and reads.
The M step updates p using **expected cell counts**, rather than read counts.
Conditional on the E step, the yield objective in log(a) is concave; a fixed
last-type gauge and an explicit numerical log-yield box are used. A proposed
yield step must improve the complete-data objective. Overall EM may still have
local optima. Neither monotonicity nor these tiny tests prove biological truth,
finite-sample coverage or literature novelty.

For the unrestricted prior, omega is updated by posterior pool frequencies;
the p result is its expected cell frequency. In the multinomial model, p is
updated by expected cell counts divided by total pool occupancy. Both versions
are retained for ablations and failure diagnosis.

Inputs: pools x genes integer read counts, genes x types reference probabilities,
known positive integer cell numbers, optional starting cell fractions/log yields.
The default weights are one. Positive fractional weights exist for exact tiny
population-distribution tests; they are not extra biological replicates.
Outputs: cell fractions, relative yields, actual observed-likelihood trace,
convergence flag and yield-bound flag. `expectation_step` exposes sufficient
statistics and latent-state posteriors for mathematical diagnostics.

```python
from emfm.models.cell_pool import fit_cell_pool_em
fit = fit_cell_pool_em(counts, reference, pool_sizes=2)
```

Exact enumeration costs C(m+K-1,K-1) states per pool size, so a cap rejects large
models before allocation. This initial implementation is for tiny mathematical
tests. Real biological matrices, parameter sweeps and model fitting must be
submitted through Slurm. The proposed data, if later obtained, must be genuine
random cell pools or honestly labeled constructed pools. Known m, common p within
each sampled population, fixed reference profiles, independent random cell
sampling and shared yields are assumptions, not discoveries. Biological
heterogeneity, uncertain occupancy, donor effects, cell-specific RNA output,
capture variation, PCR dependence and reference error need separate analysis.
Conditioning on read depth also assumes the sequencing design does not select
latent compositions through depth. Discarding failed libraries or preferentially
sequencing high-RNA pools violates the unselected-pool likelihood. Merely giving
all retained libraries equal final depth does not remove that selection bias.

Multiple pools from one donor estimate that donor's population. They do not
create independent donors for disease comparisons. A single-cell pool contains
no information on relative RNA yield after library-size conditioning. Very large
pools approach ordinary mean-mixture confounding. No existing clinical large-bulk
data should be re-labeled as small-pool data to make the method applicable.

From the repository with its package on the Python path, run:

```text
python -m unittest discover -s tests -p test_cell_pool_em.py
```

Exact population distributions are used, not real cells.

The fixed fourteen-row population check, including both populations and all
oracle/ordinary controls, is reproducible from the repository with:

```text
python scripts/check_cell_pool_hypothesis.py
```

It reads only the small hypothesis configuration, writes an ignored scalar JSON
record, and does not load biological data. It is not a Monte Carlo experiment.

The broader heterogeneity replication now requires Slurm. It checkpoints after
each row and records source/config hashes in a private persistent run directory:

```text
python scripts/check_cell_load_hypothesis.py --help
```

The earlier complete sixteen-row local development record is retained including
local-optimum and iteration-limit failures. No further case batch runs locally.
