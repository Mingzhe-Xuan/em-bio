# Count-supported source-context Slurm entry

`run.py --help` lists original raw/source inputs, independent producer statuses
and the prior failed capacity study. All source/protocol/payload SHA values are
checked before actual evaluation. Slurm and exact source are required. Use
`configs/deconvolution-count-context-v1.json`; a fresh persistent
`runs/deconvolution-count-context/<run-id>` receives all source/target results
and a complete artifact SHA manifest. Raw source templates are unchanged.
Full target traces are gzip JSONL; source bases/histories are compressed NPZ.
