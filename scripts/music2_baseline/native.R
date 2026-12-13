# Author sources are loaded verbatim into one environment; no patched updates.
args <- commandArgs(TRUE)
stopifnot(length(args)==5,nzchar(Sys.getenv("SLURM_JOB_ID")))
author <- args[1];folder <- args[2];mode <- args[3];set.seed(as.numeric(args[4]) %% .Machine$integer.max)
.libPaths(c(Sys.getenv("EMFM_MUSIC2_LIBRARY"),.libPaths()))
library(SingleCellExperiment);library(nnls);library(jsonlite)
for(name in c("analysis.R","construct.R","utils.R","music2.R")) source(file.path(author,"R",name))
reference <- Matrix::readMM(file.path(folder,"reference.mtx"))
if(Sys.getenv("EMFM_MUSIC2_COMPRESSED_REFERENCE")=="1")reference <- as(reference,"CsparseMatrix")
if(Sys.getenv("EMFM_MUSIC2_DENSE_REFERENCE")=="1")reference <- as.matrix(reference)
bulk <- t(as.matrix(read.table(file.path(folder,"queries.tsv"),sep="\t",header=FALSE)))
types <- scan(file.path(folder,"types.tsv"),quiet=TRUE)+1
donors <- scan(file.path(folder,"donors.tsv"),what="",quiet=TRUE)
ids <- scan(file.path(folder,"ids.tsv"),what="",quiet=TRUE)
roles <- scan(file.path(folder,"roles.tsv"),what="",quiet=TRUE)
cts <- paste0("ct",seq_len(as.integer(args[5])))
dimnames(reference) <- list(paste0("g",seq_len(nrow(reference))),paste0("cell",seq_len(ncol(reference))))
dimnames(bulk) <- list(rownames(reference),ids)
sce <- SingleCellExperiment(assays=list(counts=reference));sce$type <- cts[types];sce$donor <- donors
basis <- music_basis(sce,clusters="type",samples="donor",select.ct=cts,verbose=FALSE)
mass <- colMeans(basis$S,na.rm=TRUE)[cts]
warnings <- character();started <- proc.time()[3]
result <- withCallingHandlers({
 if(mode=="music") {
   # Native MuSiC drops the matrix axis for one bulk; repeat the same column
   # solely to preserve dimensions. No resampling, new sample or score unit.
   b <- if(ncol(bulk)==1)cbind(bulk,bulk) else bulk
   if(ncol(bulk)==1)colnames(b) <- c(ids,paste0(ids,"__dimension_alias"))
   fit <- music_prop(bulk.mtx=b,sc.sce=sce,clusters="type",samples="donor",select.ct=cts,verbose=FALSE)
   list(Est.prop=fit$Est.prop.weighted[ids,,drop=FALSE],convergence=NA,n.iter=NA,DE.genes=character())
 }else{
   music2_prop(bulk.control.mtx=bulk[,roles=="control",drop=FALSE],bulk.case.mtx=bulk[,roles=="case",drop=FALSE],
               sc.sce=sce,clusters="type",samples="donor",select.ct=cts)
 }
},warning=function(w){warnings<<-c(warnings,conditionMessage(w));invokeRestart("muffleWarning")})
output <- result$Est.prop[ids,cts,drop=FALSE]
stopifnot(all(is.finite(output)),all(output>=0),max(abs(rowSums(output)-1))<1e-7,
          all(is.finite(mass)),all(mass>0))
write.table(output,file.path(folder,"cell-fractions.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
write.table(mass,file.path(folder,"full-source-yields.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
writeLines(ids,file.path(folder,"output-ids.txt"));saveRDS(result,file.path(folder,"native-result.rds"))
writeLines(as.character(result$DE.genes),file.path(folder,"removed-genes.txt"))
write_json(list(function_name=if(mode=="music")"music_prop" else "music2_prop",native_convergence=result$convergence,
 native_iterations=result$n.iter,not_converged_ids=result$id.not.converge,
 removed_genes=if("DE.genes" %in% names(result))length(result$DE.genes) else NULL,
 removed_genes_available="DE.genes" %in% names(result),
 native_defaults_preserved=TRUE,reference_rows=ncol(reference),query_rows=length(ids),
 control_rows=sum(roles=="control"),case_rows=sum(roles=="case"),seconds=unname(proc.time()[3]-started),
 RNA_readout="Native cell fractions times original-panel source mean cell RNA yield; assumes source yields transfer to query",
 native_convergence_semantics="Original MuSiC2 wrapper may stop with one unresolved case; retained unchanged",
 warnings=warnings,input_reference_class=class(reference),R_version=R.version.string,nnls_version=as.character(packageVersion("nnls"))),
 file.path(folder,"status.json"),auto_unbox=TRUE,pretty=TRUE,na="null",null="null")
