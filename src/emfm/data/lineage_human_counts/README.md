# Optional human observed-count inputs

`prepare_tasks(metadata, plan, columns)` turns the audited seven-field human
catalog into the existing observed-count study array contract. It does not
change the old LARRY input preparation, model or study defaults.

Raw `clone_id` or `well_id` presence determines valid assignment. Missing rows
are explicitly excluded/reported, or an optional strict policy fails. Unknown
conditions can be excluded or retained as a separate stratum. Alias links
between raw clone IDs, wells and composite labels define global fold groups;
the same groups always receive the same role in every task.

Domains are adjacent *released* time groups selected by early count capacity
only. Later zeros remain outcomes. This does not establish complete physical
sampling schedules or identify extinction. Saved early cell positions, mark
codes and uniforms reconstruct exactly the retained cells for later RNA/FM
comparators. Technical masks are nested and are not biological replicates.

The output includes every selected domain's role/mask readiness and excluded
capacity domains. No unready task is silently removed. Actual metadata reads,
array creation and future fitting must run on Slurm; local tests use tiny data.
