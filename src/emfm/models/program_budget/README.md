# Type-specific RNA program budgets

`ProgramBudget(counts[G], reference[G,K,D], groups[G], expansion=0)` models
global RNA masses `v[M,K,D]`, with original type RNA readout `sum_{m,d} v`.
Within a program use normalized source signatures. Type k assigns between
source-defined L[m,k] and U[m,k] of its total RNA to program m. These are linear
homogeneous inequalities, not a shared donor coordinate across programs/types.

`expansion=0` uses source extrema; epsilon expands them toward [0,1]; epsilon=1
removes the constraint and recovers the old independent-program statistical
family. Every full source convex mixture remains feasible at every expansion.
Empirical extrema are a transfer assumption, not confidence intervals.
All original genes/counts are used; observed program mass is **not** fixed.

`fit_budget(..., solver='direct'|'em')` fits the same convex likelihood.
The EM E step assigns RNA to program/type/template. The M step preserves
posterior type mass and projects its program proportions via
`b_m=clip(a_m/lambda,L_m,U_m)`, including zero-posterior slack cases. Template
proportions inside a program follow their posterior. The linear minimization
oracle sorts program costs and fills budget slack, then chooses a type.
It supplies a global likelihood gap independently of solver success.

Direct fitting uses SLSQP followed by feasible conditional-gradient polishing.
EM can be slow or lock zero components: neither its iteration count nor a
solver status establishes a global optimum. Timing includes certification.
An optimal fitted distribution need not identify a unique type readout;
the returned flag deliberately makes no data-identification claim. Such
ambiguity requires a separate diagnostic before scientific scoring.

These are optional biological assumptions and standard optimization tools.
No novelty follows merely from combining budgets with EM or convex fitting.
