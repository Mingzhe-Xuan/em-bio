# Exact original ExpressionSet assay/phenotypes; no package installation needed.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(nzchar(Sys.getenv("SLURM_JOB_ID")), length(args)==3, dir.exists(args[3]))
x <- readRDS(args[1])
assay <- attr(x,"assayData")
stopifnot(is.environment(assay) || is.list(assay))
counts <- assay[["exprs"]]
meta <- attr(attr(x,"phenoData"),"data")
stopifnot(is.matrix(counts), is.numeric(counts), is.data.frame(meta),
          identical(colnames(counts),rownames(meta)),
          !anyDuplicated(rownames(counts)), !anyDuplicated(colnames(counts)),
          all(is.finite(counts)), all(counts>=0), all(colSums(counts)>0))
con <- gzfile(file.path(args[3],paste0(args[2],"-counts.tsv.gz")),"wt")
write.table(data.frame(gene_id=rownames(counts),counts,check.names=FALSE),con,
            sep="\t",quote=TRUE,row.names=FALSE,col.names=c("gene_id",colnames(counts)))
close(con)
write.table(data.frame(sample_id=rownames(meta),meta,check.names=FALSE),
            file.path(args[3],paste0(args[2],"-metadata.tsv")),
            sep="\t",quote=TRUE,row.names=FALSE)
cat("EXPORTED",args[2],nrow(counts),ncol(counts),"fractional_entries",sum(counts!=round(counts)),"\n")
