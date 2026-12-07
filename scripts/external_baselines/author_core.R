args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==3)
method <- args[1]; author <- args[2]; folder <- args[3]
stopifnot(method %in% c("epic","epic-variance"))
source(file.path(author,"R","EPIC_fun.R"))
profile <- as.matrix(read.table(file.path(folder,"profile.tsv"),sep="\t",header=FALSE))
bulk <- t(as.matrix(read.table(file.path(folder,"queries.tsv"),sep="\t",header=FALSE)))
genes <- paste0("g",seq_len(nrow(profile))); types <- paste0("t",seq_len(ncol(profile)))
dimnames(profile) <- list(genes,types);dimnames(bulk) <- list(genes,paste0("s",seq_len(ncol(bulk))))
reference <- list(refProfiles=profile,sigGenes=genes)
if(method=="epic-variance"){
  variability <- as.matrix(read.table(file.path(folder,"variability.tsv"),sep="\t",header=FALSE))
  dimnames(variability) <- dimnames(profile);reference$refProfiles.var <- variability
}
result <- EPIC(bulk=bulk,reference=reference,mRNA_cell=setNames(rep(1,length(types)),types),
               withOtherCells=FALSE,constrainedSum=TRUE)
stopifnot(identical(rownames(result$mRNAProportions),colnames(bulk)),
          identical(colnames(result$mRNAProportions),types))
write.table(result$mRNAProportions,file.path(folder,"output.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
write.table(result$fit.gof$convergeCode,file.path(folder,"codes.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
