# Source precision diagnostic

This optional diagnostic separates source read sampling from reproducible donor/type expression differences. It does not estimate a bulk composition or replace an existing model.

`closed_form_profiles(counts, pseudocount=...)` accepts integer G×K×D **training-half** counts. Saturated profiles retain every type/donor interaction. The equal-log common model projects log profiles onto a gene/type baseline plus a shared gene/donor effect, then normalizes each library. The third, count-common model uses the unchanged [count-context IPF](../count_context/README.md).

`heldout_score(validation, probability, training, support_count=20)` reports raw held-out conditional multinomial NLL/read and KL, including genes unobserved during training. Empty validation libraries and unavailable profiles remain explicit invalid records. A secondary conditional score uses genes with at least 20 training counts; it cannot override the primary all-gene result. Validation counts never enter estimation, smoothing, or support selection.

All estimators and scores are existing statistical tools. This module tests a biological premise; it is not an algorithm novelty claim.
