# Export immutable source counts and reference labels to task-local temporary TSVs.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(nzchar(Sys.getenv("SLURM_JOB_ID")), length(args)==2, dir.exists(args[2]))
for (name in c("morandini_counts.rds", "linsley_purified_counts.rds")) {
  values <- as.matrix(readRDS(file.path(args[1],name)))
  stopifnot(is.numeric(values), !is.null(rownames(values)), !is.null(colnames(values)),
            !anyDuplicated(rownames(values)), !anyDuplicated(colnames(values)),
            all(is.finite(values)), all(values>=0), all(values==round(values)))
  out <- data.frame(gene_id=rownames(values), values, check.names=FALSE)
  names(out) <- c("gene_id", colnames(values))
  write.table(out, file=file.path(args[2],paste0(name,".tsv")), sep="\t", quote=TRUE, row.names=FALSE)
}
labels <- readRDS(file.path(args[1],"linsley_purified_pure_cell_type.rds"))
stopifnot(is.data.frame(labels), identical(names(labels),c("sample","pure_cell_type")))
write.table(labels, file=file.path(args[2],"reference-labels.tsv"), sep="\t", quote=TRUE, row.names=FALSE)
