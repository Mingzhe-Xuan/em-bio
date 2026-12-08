args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==5)
method <- args[1]; author <- args[2]; folder <- args[3]
cpu <- as.integer(args[4]);set.seed(as.numeric(args[5]) %% .Machine$integer.max)
readmat <- function(name) as.matrix(read.table(file.path(folder,name),sep="\t",header=FALSE))
profile <- readmat("profile.tsv");bulk <- t(readmat("queries.tsv"))
if(method!="mead-core"){
  reference <- as.matrix(Matrix::readMM(file.path(folder,"reference.mtx")))
  types <- scan(file.path(folder,"types.tsv"),quiet=TRUE)+1
}
genes <- paste0("g",seq_len(nrow(profile)));cts <- paste0("t",seq_len(ncol(profile)))
dimnames(profile) <- list(genes,cts);dimnames(bulk) <- list(genes,paste0("s",seq_len(ncol(bulk))))
if(method!="mead-core") dimnames(reference) <- list(genes,paste0("r",seq_len(ncol(reference))))
codes <- rep(0,ncol(bulk));details <- character()
if(method=="mead-core"){
  source(file.path(author,"R","estimation_func.R"))
  uncertainty <- readmat("variance.tsv")
  result <- MEAD_est(y=bulk,X=profile,Vg=uncertainty,w=NULL,calc_var=FALSE)
  output <- t(result$p_hat)
  details <- "Unmodified author MEAD_est; documented w=NULL uniform-weight point setting, calc_var=FALSE omits intervals without changing point equation. Not full SCE/vashr pipeline. Biological paired or explicitly technical diagonal reference uncertainty."
}else if(method=="mead-native-weighted"){
  library(SingleCellExperiment);library(vashr)
  source(file.path(author,"R","MEAD.R"));source(file.path(author,"R","preprocessing.R"));source(file.path(author,"R","estimation_func.R"))
  donors <- scan(file.path(folder,"groups.tsv"),what="",quiet=TRUE)
  ref <- SingleCellExperiment(assays=list(counts=reference))
  ref$cell_type <- cts[types];ref$individual <- donors
  pre <- MEAD_preprocessing(bulk,ref,cell_types=cts)
  design <- MEAD_getX(pre$ref,pre$cell_types,pre$individuals)
  result <- MEAD_est(pre$bulk,design$X,design$V,design$w,calc_var=FALSE)
  output <- t(result$p_hat)
  visible <- rownames(reference) %in% rownames(pre$ref)
  retained <- colSums(reference[visible,,drop=FALSE])/colSums(reference)
  retained <- vapply(seq_along(cts),function(j)mean(retained[types==j]),numeric(1))
  write.table(retained,file.path(folder,"retained.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
  write.table(output,file.path(folder,"native.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
  details <- paste("Unmodified MEAD default source filtering, real biological donors, vashr reference weights, native point equation; intervals omitted only. Retained genes",sum(visible),"; full-panel RNA readout declares source retained-mass transfer.")
}else if(method %in% c("dcq-relative","dcq-positive-adaptation")){
  source(file.path(author,"R","deconvolution.R"))
  result <- dcq(profile,sweep(bulk,2,colSums(bulk),"/")*1e6,data.frame(gene=genes))
  native <- result$average
  write.table(native,file.path(folder,"native.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
  output <- pmax(native,0)
  if(method=="dcq-positive-adaptation"){
    stopifnot(all(rowSums(output)>0));output <- output/rowSums(output)
  }else{output <- native;codes <- rep(1,nrow(output))}
  details <- "Explicit working adaptation: positive-part native DCQ coefficients normalized to simplex; defaults .05/.2/3/1 preserved. Native relative output retained."
}else if(method %in% c("blend-emmap-core","blend-emmap-full-rna","blend-default-full-rna")){
  source(file.path(author,"R","BLEND_EMMAP.R"))
  Rcpp::sourceCpp(file.path(author,"src","code.cpp"),cacheDir=file.path(Sys.getenv("TMPDIR"),"rcpp-blend"))
  phi <- lapply(seq_along(cts),function(j)reference[,types==j,drop=FALSE])
  # Same native reference-support filter and normalization as BLEND(), while
  # retaining the complete fixed benchmark panel supplied to its EMMAP core.
  visible <- Reduce(`&`,lapply(phi,function(y)rowSums(y)>0))
  if(method=="blend-default-full-rna"){
    library(BLEND)
    marker <- file.path(find.package("BLEND"),"external-author-source.txt")
    stopifnot(file.exists(marker),identical(trimws(readLines(marker)),normalizePath(author)))
    names(phi) <- cts
    # The native wrapper drops matrix dimensions for a single bulk. Repeat
    # that same input internally; no new observation or evaluation unit.
    native_bulk <- if(ncol(bulk)==1)cbind(bulk,bulk) else bulk
    visible <- visible & edgeR::filterByExpr(native_bulk)
    result <- BLEND::BLEND(native_bulk,phi,ncore=cpu)
    output <- result$cellular_fraction[seq_len(ncol(bulk)),,drop=FALSE]
    reference_weights <- lapply(result$reference_mix_prop,function(w){
      matrix(w,nrow=ncol(native_bulk))[seq_len(ncol(bulk)),,drop=FALSE]
    })
    codes <- rep(0,nrow(output))
    details <- "Unmodified installed default BLEND/mixSQP pipeline including native edgeR filtering; one-column API workaround repeats only the same query internally, never a new sample. Native reference mixtures retained for explicit full source-panel RNA extrapolation."
  }else{
  stopifnot(sum(visible)>length(cts))
  phi <- lapply(phi,function(y){z <- y[visible,,drop=FALSE];sweep(z,2,colSums(z),"/")})
  results <- lapply(seq_len(ncol(bulk)),function(i)BLEND_EMMAP(bulk[visible,i],phi,1.00001,1.00001))
  output <- do.call(rbind,lapply(results,function(y)y[[1]]))
  codes <- vapply(results,function(y)as.integer(y$n.cvg>=5000),integer(1))
  details <- paste("Unedited author EMMAP core; 5000 iterations, 1e-5 threshold; grouped real source references; reference-support genes",sum(visible),"; excludes full-package edgeR bulk-dependent prefilter, uses fixed benchmark panel.")
    reference_weights <- lapply(seq_along(cts),function(j)do.call(rbind,lapply(results,function(y)y[[2]][[j]])))
  }
  if(method!="blend-emmap-core"){
    retained <- colSums(reference[visible,,drop=FALSE])/colSums(reference)
    write.table(retained,file.path(folder,"retained.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
    write.table(do.call(cbind,reference_weights),file.path(folder,"reference-weights.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
    write.table(output,file.path(folder,"native.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
  }
}else if(method %in% c("bayesprism","bayesprism-full-rna")){
  library(BayesPrism)
  package <- normalizePath(find.package("BayesPrism"));manifest <- file.path(package,"external-author-source.txt")
  stopifnot(file.exists(manifest),identical(trimws(readLines(manifest)),normalizePath(file.path(author,"BayesPrism"))))
  prism <- new.prism(reference=t(reference),mixture=t(bulk),input.type="count.matrix",
                     cell.type.labels=cts[types],cell.state.labels=cts[types],key=NULL)
  result <- run.prism(prism,n.cores=cpu)
  output <- get.fraction(result,which.theta="final",state.or.type="type")
  output <- output[colnames(bulk),cts,drop=FALSE]
  write.table(output,file.path(folder,"native.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
  writeLines(colnames(prism@mixture),file.path(folder,"selected-genes.txt"))
  details <- "Unmodified installed BayesPrism package; full native Gibbs defaults and final theta; no rounding fractional observed counts."
}else stop("Unknown author method")
write.table(output,file.path(folder,"output.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
write.table(codes,file.path(folder,"codes.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
writeLines(details,file.path(folder,"details.txt"))
