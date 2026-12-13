# Read a completed native return; no estimator or author function is called.
args <- commandArgs(TRUE)
stopifnot(length(args)==3,nzchar(Sys.getenv("SLURM_JOB_ID")))
.libPaths(c(args[3],.libPaths()));library(jsonlite)
input<-args[1];output<-args[2]
stopifnot(!dir.exists(output));dir.create(output,recursive=TRUE)
result<-readRDS(file.path(input,"native-result.rds"))
stopifnot(is.list(result),is.logical(result$convergence),length(result$convergence)==1,
          !is.na(result$convergence),is.null(result$DE.genes))
ids<-readLines(file.path(input,"ids.tsv"))
stopifnot(identical(ids,readLines(file.path(input,"output-ids.txt"))))
types<-scan(file.path(input,"types.tsv"),quiet=TRUE)
cts<-paste0("ct",seq_len(max(types)+1))
estimate<-result$Est.prop[ids,cts,drop=FALSE]
old<-as.matrix(read.table(file.path(input,"cell-fractions.tsv"),sep="\t"))
stopifnot(identical(dim(old),dim(estimate)),all(is.finite(estimate)),all(estimate>=0),
          max(abs(rowSums(estimate)-1))<1e-7,max(abs(unname(estimate)-old))<1e-12)
mass<-scan(file.path(input,"full-source-yields.tsv"),quiet=TRUE)
stopifnot(length(mass)==ncol(estimate),all(is.finite(mass)),all(mass>0))
roles<-readLines(file.path(input,"roles.tsv"));stopifnot(length(roles)==length(ids))
write.table(estimate,file.path(output,"cell-fractions.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
write.table(mass,file.path(output,"full-source-yields.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
writeLines(ids,file.path(output,"output-ids.txt"))
de_available<-"DE.genes" %in% names(result)
write_json(list(function_name="music2_prop",native_convergence=result$convergence,
 native_iterations=result$n.iter,not_converged_ids=result$id.not.converge,
 removed_genes=if(de_available)length(result$DE.genes) else NULL,removed_genes_available=de_available,
 native_defaults_preserved=TRUE,reference_rows=length(types),query_rows=length(ids),
 control_rows=sum(roles=="control"),case_rows=sum(roles=="case"),seconds=NULL,
 warnings=NULL,warnings_unavailable=TRUE,export_recovered_without_refit=TRUE,
 R_version=R.version.string),file.path(output,"status.json"),auto_unbox=TRUE,pretty=TRUE,na="null",null="null")
