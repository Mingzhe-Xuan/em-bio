# Efficiency workers

`statistical_worker.py` replays one complete original external-baseline fold.
It preserves every source row, all permitted calibration labels, all queries,
the original fold seed and author Provider. It never reads `evaluation.npz`.
Cold mode executes one native call in a fresh process; warm mode initializes a
provider, performs one separately recorded warmup, and recomputes five outputs.
There is no answer cache. Native methods that re-estimate a signature inside
each call still pay that cost, even in warm mode.

Source loading/pooling replay, provider loading, native calls and calibration
have separate stage records. An outer fresh-process timer is required to include
Python imports and startup in cold cost. An isolated Slurm controller must verify
original producer pins and prediction/eligibility replay before accepting these
timings. Native FM/LoRA/pseudomixture workers and the main estimator require their
own original-budget adapters; this worker does not substitute weaker readouts.

The complete [measurement protocol](../../docs/research/deconvolution-completion-evidence-v1.md)
requires the same predeclared workload, CPU/GPU resources and cache semantics
across methods. Worker implementation does not constitute measured results.
