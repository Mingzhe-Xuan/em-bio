# Export the immutable small observed-flow table, without normalization.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(nzchar(Sys.getenv("SLURM_JOB_ID")), length(args)==1)
x <- readRDS(args[1])
stopifnot(is.matrix(x) || is.data.frame(x))
values <- as.matrix(x)
stopifnot(is.numeric(values), !is.null(rownames(values)), !is.null(colnames(values)),
          !anyDuplicated(rownames(values)), !anyDuplicated(colnames(values)),
          all(is.finite(values)))
out <- data.frame(sample_id=colnames(values), t(values), check.names=FALSE)
names(out) <- c("sample_id", rownames(values))
write.table(out, file=stdout(), sep="\t", quote=TRUE, row.names=FALSE, na="NA")
