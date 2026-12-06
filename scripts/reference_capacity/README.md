# Slurm oracle diagnostic

`run.py` requires the independent `configs/deconvolution-reference-capacity-v1.json`, original raw input/status, original baseline screen/status, completed initialization screen/status, owned storage root, fresh run ID and exact submitted source. It refuses non-Slurm execution; all parent hashes, protocols, producer source and independent successful status are validated before real processing.

The protocol records 528 optimizer/root/closed-form attempts and 1,248 profile predictions. It tests empirical reference capacity and whether paired gene-bias information predicts a masked cell type. Pure labels and known anchor counts make it **nondeployable oracle diagnosis**, never a method's fraction-accuracy victory. Split halves, repeated directions and queried types are not extra biological donors. All arrays, traces and generated artifacts remain outside Git.
