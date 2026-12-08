# Original native biological FM controls

`encoding.py` uses the same four pinned publisher checkpoints, native tokenizers,
and complete feature views as the original technical task controls. It accepts
the original biological gene IDs/counts and donor/type pools; no target labels
enter the encoder. Identical gene IDs are merged with exact count conservation.
Model vocabulary coverage and native count formats are recorded per case.

Geneformer retains all last/penultimate mean views and, for cancer104M, both CLS
views; their fixed concatenation follows the original sorted view order. The
original pseudo-count encoder is reused only as a label-free count encoder;
actual biological rows receive an additional independent author-loader replay
on the exact first tokens, using the original 1e-4 tolerance. No pseudo labels
are introduced by encoding.

State retains cell, dataset and full views. Every captured native token row is
replayed against unmodified native inference before adoption, with the original
1e-4 tolerance. Captured IDs, weights, masks and protein table identity are saved
for the original optional LoRA control; this encoding stage does not train it.
All actual model loading/encoding runs through one allocated Slurm GPU.
