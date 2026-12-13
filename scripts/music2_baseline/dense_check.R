# Representation equivalence at the same counts, not a new model.
args <- commandArgs(TRUE);stopifnot(length(args)==4,nzchar(Sys.getenv("SLURM_JOB_ID")))
.libPaths(c(args[4],.libPaths()));library(SingleCellExperiment);library(nnls);library(jsonlite)
for(name in c("analysis.R","construct.R","utils.R","music2.R"))source(file.path(args[1],"R",name))
p<-args[2];out<-args[3];dir.create(out,recursive=TRUE,showWarnings=FALSE)
x<-as(Matrix::readMM(file.path(p,"reference.mtx")),"CsparseMatrix");types<-scan(file.path(p,"types.tsv"),quiet=TRUE)+1
donors<-scan(file.path(p,"donors.tsv"),what="",quiet=TRUE);cts<-paste0("ct",seq_len(max(types)))
dimnames(x)<-list(paste0("g",seq_len(nrow(x))),paste0("cell",seq_len(ncol(x))))
z<-as.matrix(x);stopifnot(identical(as.matrix(x),z))
make<-function(a){s<-SingleCellExperiment(assays=list(counts=a));s$type<-cts[types];s$donor<-donors;s}
t<-proc.time()[3];b1<-music_basis(make(x),clusters="type",samples="donor",select.ct=cts,verbose=FALSE);compressed<-unname(proc.time()[3]-t)
t<-proc.time()[3];b2<-music_basis(make(z),clusters="type",samples="donor",select.ct=cts,verbose=FALSE);dense<-unname(proc.time()[3]-t)
stopifnot(identical(b1,b2))
bulk<-t(as.matrix(read.table(file.path(p,"queries.tsv"),sep="\t")));ids<-scan(file.path(p,"ids.tsv"),what="",quiet=TRUE)
dimnames(bulk)<-list(rownames(x),ids)
if(ncol(bulk)==1){bulk<-cbind(bulk,bulk);colnames(bulk)<-c(ids,paste0(ids,"__dimension_alias"))}
t<-proc.time()[3];fit<-music_prop(bulk.mtx=bulk,sc.sce=make(z),clusters="type",samples="donor",select.ct=cts,verbose=FALSE)
original<-as.matrix(read.table(file.path(p,"cell-fractions.tsv"),sep="\t"));estimate<-fit$Est.prop.weighted[ids,cts,drop=FALSE]
delta<-max(abs(unname(estimate)-original));stopifnot(delta<1e-12)
write_json(list(exact_counts_identical=TRUE,all_native_basis_arrays_identical=TRUE,prediction_max_absolute_difference=delta,
 compressed_basis_seconds=compressed,dense_basis_seconds=dense,dense_native_seconds=unname(proc.time()[3]-t),
 dense_bytes=as.numeric(object.size(z))),file.path(out,"completed-equivalence.json"),auto_unbox=TRUE,pretty=TRUE)
