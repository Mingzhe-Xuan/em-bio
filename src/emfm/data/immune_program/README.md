# Paired immune-reference data

`load_kang_export(directory, plan)` validates the exact sparse arrays and
positional metadata exported from the official muscData EH2259 R workspace.
The source is genes-by-cells CSC; the same arrays represent cells-by-genes CSR.
The conversion is tested with an explicit tiny dense matrix.

The loader preserves all cells, genes, missing labels and source units. It
reports donor/condition/type counts before any biological selection. The data
are single-cell observations for controlled deconvolution mixtures, not
measured physical bulk proportions. Actual exports and validation run on Slurm.
