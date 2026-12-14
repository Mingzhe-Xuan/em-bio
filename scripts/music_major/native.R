# Source files stay unchanged. Compatibility and deterministic caching are explicit.
args<-commandArgs(TRUE);stopifnot(length(args)==3,nzchar(Sys.getenv("SLURM_JOB_ID")))
.libPaths(c(args[3],.libPaths()));library(SingleCellExperiment);library(nnls);library(jsonlite);library(Biobase)
author<-args[1];folder<-args[2];request<-fromJSON(file.path(folder,"request.json"))
env<-new.env(parent=globalenv())
for(name in c("analysis.R","construct.R","utils.R","music2.R"))sys.source(file.path(author,"R",name),envir=env)
if(request$mode=="music2-t"){
  # Upstream issue #121: a matrix is already an expression matrix.
  env$exprs<-function(object)if(is.matrix(object))object else Biobase::exprs(object)
}
x<-as(Matrix::readMM(file.path(folder,"reference.mtx")),"CsparseMatrix")
types<-scan(file.path(folder,"types.tsv"),quiet=TRUE)+1;groups<-scan(file.path(folder,"groups.tsv"),what="",quiet=TRUE)
query<-t(as.matrix(read.table(file.path(folder,"queries.tsv"),sep="\t")))
cts<-paste0("ct",seq_len(request$k));genes<-paste0("g",seq_len(nrow(x)));ids<-paste0("q",seq_len(ncol(query)))
dimnames(x)<-list(genes,paste0("r",seq_len(ncol(x))));dimnames(query)<-list(genes,ids)
sce<-SingleCellExperiment(assays=list(counts=x));sce$ctype<-cts[types];sce$reference_group<-groups
base_basis<-env$music_basis;cache_keys<-list();cache_values<-list();hits<-0L;misses<-0L
if(request$cache_basis){
  env$music_basis<-function(x,non.zero=TRUE,markers=NULL,clusters,samples,select.ct=NULL,cell_size=NULL,ct.cov=FALSE,verbose=TRUE){
    key<-list(rownames(x),colnames(x),non.zero,clusters,samples,select.ct,cell_size,ct.cov)
    found<-which(vapply(cache_keys,function(old)identical(old,key),logical(1)))
    if(length(found)){z<-cache_values[[found[1]]];hits<<-hits+1L}else{
      z<-base_basis(x,non.zero=non.zero,markers=NULL,clusters=clusters,samples=samples,select.ct=select.ct,cell_size=cell_size,ct.cov=ct.cov,verbose=verbose)
      cache_keys[[length(cache_keys)+1L]]<<-key;cache_values[[length(cache_values)+1L]]<<-z;misses<<-misses+1L
    }
    if(!is.null(markers)){
      selected<-intersect(unlist(markers),rownames(z$Disgn.mtx))
      for(name in c("Disgn.mtx","M.theta","Sigma"))if(!is.null(z[[name]]))z[[name]]<-z[[name]][selected,,drop=FALSE]
      if(!is.null(z$Sigma.ct))z$Sigma.ct<-z$Sigma.ct[,selected,drop=FALSE]
    }
    z
  }
}
inner_status<-character();base_basic<-env$music.basic
env$music.basic<-function(...){answer<-base_basic(...);inner_status<<-c(inner_status,answer$converge);answer}
started<-proc.time()[3];basis<-env$music_basis(sce,clusters="ctype",samples="reference_group",select.ct=cts,verbose=FALSE)
mass<-colMeans(basis$S,na.rm=TRUE)[cts];stopifnot(all(is.finite(mass)),all(mass>0))
profile<-matrix(0,nrow=nrow(x),ncol=request$k,dimnames=list(genes,cts))
profile[rownames(basis$Disgn.mtx),]<-basis$Disgn.mtx
profile<-sweep(profile,2,colSums(profile),"/")
depth<-median(colSums(query));model_query<-query
if(request$balance_library)model_query<-sweep(query,2,colSums(query),"/")*depth
w<-as.matrix(read.table(file.path(folder,"control-weights.tsv"),sep="\t"));cw<-as.matrix(read.table(file.path(folder,"case-weights.tsv"),sep="\t"))
control<-profile%*%t(w)*depth;probes<-profile%*%t(cw)*depth
colnames(control)<-paste0("source_control",seq_len(ncol(control)));colnames(probes)<-paste0("source_probe",seq_len(ncol(probes)))
answer<-matrix(NaN,nrow=ncol(query),ncol=request$k,dimnames=list(ids,cts));stopped<-rep(FALSE,nrow(answer));details<-list();warnings<-character()
extract<-function(result,desired){
  observed<-colnames(result);missing<-setdiff(cts,observed)
  if(length(missing)&&!request$allow_dropped_types)stop(paste("Native output dropped reference types:",paste(missing,collapse=",")))
  value<-matrix(0,nrow=length(desired),ncol=length(cts),dimnames=list(desired,cts))
  value[,intersect(cts,observed)]<-result[desired,intersect(cts,observed),drop=FALSE]
  attr(value,"native_dropped_types")<-missing;value
}
fit_music<-function(bulk){
  wanted<-colnames(bulk)
  if(ncol(bulk)==1){bulk<-cbind(bulk,bulk);colnames(bulk)<-c(wanted,paste0(wanted,"_axis_alias"))}
  fit<-env$music_prop(bulk.mtx=bulk,sc.sce=sce,clusters="ctype",samples="reference_group",select.ct=cts,verbose=FALSE)
  list(value=extract(fit$Est.prop.weighted,wanted),stopped=TRUE,fit=fit,function_name="music_prop")
}
fit_music2<-function(controls,cases){
  set.seed(as.integer(request$native_seed))
  fun<-if(request$mode=="music2-t")env$music2_prop_t_statistics else env$music2_prop
  fit<-fun(bulk.control.mtx=controls,bulk.case.mtx=cases,sc.sce=sce,clusters="ctype",samples="reference_group",select.ct=cts)
  list(value=extract(fit$Est.prop,c(colnames(controls),colnames(cases))),stopped=isTRUE(fit$convergence),fit=fit,
       function_name=if(request$mode=="music2-t")"music2_prop_t_statistics" else "music2_prop")
}
execute<-function(index,controls,cases,kind){
  before<-length(inner_status);time<-proc.time()[3]
  result<-tryCatch(withCallingHandlers(if(kind=="music")fit_music(cases) else fit_music2(controls,cases),
    warning=function(w){warnings<<-c(warnings,conditionMessage(w));invokeRestart("muffleWarning")}),error=function(e)e)
  if(inherits(result,"error")){details[[length(details)+1]]<<-list(query_indices=index,error=conditionMessage(result),seconds=unname(proc.time()[3]-time));return(invisible(NULL))}
  desired<-ids[index];values<-result$value[desired,,drop=FALSE]
  stopifnot(all(is.finite(values)),all(values>=0),max(abs(rowSums(values)-1))<1e-7)
  answer[index,]<<-values;stopped[index]<<-result$stopped
  saveRDS(result$fit,file.path(folder,paste0("native-",length(details),".rds")))
  details[[length(details)+1]]<<-list(query_indices=index,function_name=result$function_name,native_convergence=result$stopped,
    native_iterations=result$fit$n.iter,not_converged_ids=result$fit$id.not.converge,
    removed_genes=if("DE.genes"%in%names(result$fit))length(result$fit$DE.genes) else NULL,
    native_dropped_types=attr(result$value,"native_dropped_types"),real_queries=length(index),
    control_rows=if(is.null(controls))0 else ncol(controls),case_rows=ncol(cases),
    inner_calls=length(inner_status)-before,seconds=unname(proc.time()[3]-time))
}
if(request$mode=="music"){
  execute(seq_len(ncol(query)),NULL,model_query,"music")
}else if(request$design=="native-conditions"){
  roles<-readLines(file.path(folder,"roles.tsv"))
  execute(seq_len(ncol(query)),query[,roles=="control",drop=FALSE],query[,roles=="case",drop=FALSE],"music2")
}else if(request$design=="individual"){
  for(i in seq_len(ncol(query)))execute(i,control,cbind(model_query[,i,drop=FALSE],probes),"music2")
}else{
  count<-ncol(query);add<-request$case_probe_policy=="always" || (request$case_probe_policy=="structural" && (count<4 || round(count*.5)<request$k))
  execute(seq_len(count),control,if(add)cbind(model_query,probes) else model_query,"music2")
}
write.table(answer,file.path(folder,"coefficients.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE,na="NaN")
write.table(mass,file.path(folder,"full-source-yields.tsv"),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
write_json(list(author_stopped=as.list(stopped),mode=request$mode,unit=request$unit,design=request$design,
  calls=details,seconds=unname(proc.time()[3]-started),basis_cache_hits=hits,basis_cache_misses=misses,
  inner_native_stop_histogram=as.list(table(inner_status)),warnings=warnings,
  matrix_exprs_compatibility=request$mode=="music2-t",reference_probes_are_independent_biological_samples=FALSE,
  native_seed=request$native_seed,R_version=R.version.string,nnls_version=as.character(packageVersion("nnls"))),file.path(folder,"status.json"),auto_unbox=TRUE,pretty=TRUE,null="null",na="null")
