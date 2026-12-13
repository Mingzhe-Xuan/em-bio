# Slurm-only representation diagnostic; no alteration of inference functions.
args <- commandArgs(TRUE)
stopifnot(length(args)==4,nzchar(Sys.getenv("SLURM_JOB_ID")))
.libPaths(c(args[4],.libPaths()));library(SingleCellExperiment);library(nnls);library(jsonlite)
for(name in c("analysis.R","construct.R","utils.R","music2.R"))source(file.path(args[1],"R",name))
p <- args[2];out <- args[3];dir.create(out,recursive=TRUE,showWarnings=FALSE)
x <- Matrix::readMM(file.path(p,"reference.mtx"));types <- scan(file.path(p,"types.tsv"),quiet=TRUE)+1
donors <- scan(file.path(p,"donors.tsv"),what="",quiet=TRUE);cts <- paste0("ct",seq_len(max(types)))
dimnames(x) <- list(paste0("g",seq_len(nrow(x))),paste0("cell",seq_len(ncol(x))))
z <- as(x,"CsparseMatrix");stopifnot(identical(as.matrix(x),as.matrix(z)))
make <- function(x){s <- SingleCellExperiment(assays=list(counts=x));s$type <- cts[types];s$donor <- donors;s}
times <- numeric(2);names(times) <- c("triplet","compressed")
t <- proc.time()[3];b1 <- music_basis(make(x),clusters="type",samples="donor",select.ct=cts,verbose=FALSE);times[1] <- proc.time()[3]-t
t <- proc.time()[3];b2 <- music_basis(make(z),clusters="type",samples="donor",select.ct=cts,verbose=FALSE);times[2] <- proc.time()[3]-t
stopifnot(identical(b1,b2))
write_json(list(exact_counts_identical=TRUE,all_native_basis_arrays_identical=TRUE,
 triplet_basis_seconds=times[1],compressed_basis_seconds=times[2],class_before=class(x),class_after=class(z)),
 file.path(out,"basis-equivalence.json"),auto_unbox=TRUE,pretty=TRUE)
bulk <- t(as.matrix(read.table(file.path(p,"queries.tsv"),sep="\t")))
ids <- scan(file.path(p,"ids.tsv"),what="",quiet=TRUE);dimnames(bulk) <- list(rownames(x),ids)
if(ncol(bulk)==1){bulk <- cbind(bulk,bulk);colnames(bulk) <- c(ids,paste0(ids,"__dimension_alias"))}
t <- proc.time()[3];fit <- music_prop(bulk.mtx=bulk,sc.sce=make(z),clusters="type",samples="donor",select.ct=cts,verbose=FALSE)
original <- as.matrix(read.table(file.path(p,"cell-fractions.tsv"),sep="\t"))
estimate <- fit$Est.prop.weighted[ids,cts,drop=FALSE]
delta <- max(abs(unname(estimate)-original));stopifnot(delta<1e-12)
write_json(list(exact_counts_identical=TRUE,all_native_basis_arrays_identical=TRUE,prediction_max_absolute_difference=delta,
 compressed_native_seconds=unname(proc.time()[3]-t),basis_seconds=as.list(times),input_class=class(z)),
 file.path(out,"completed-equivalence.json"),auto_unbox=TRUE,pretty=TRUE)
