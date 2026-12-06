# Base-R raw attribute export; no SingleCellExperiment methods or filtering.
stopifnot(nzchar(Sys.getenv("SLURM_JOB_ID")))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
input <- args[1]; output <- args[2]
stopifnot(file.exists(input), dir.exists(output))
environment <- new.env(parent=emptyenv())
loaded <- load(input, envir=environment)
candidates <- loaded[vapply(loaded, function(name) {
    value <- get(name, envir=environment)
    isS4(value) && !is.null(attr(value,"assays")) && !is.null(attr(value,"colData"))
}, logical(1))]
stopifnot(length(candidates)==1)
sce <- get(candidates[1], envir=environment)
extract_list <- function(value) {
    if (is.list(value)) return(value)
    result <- attr(value,"listData")
    stopifnot(is.list(result))
    result
}
assays <- extract_list(attr(attr(sce,"assays"),"data"))
stopifnot("counts" %in% names(assays))
counts <- assays[["counts"]]
stopifnot("dgCMatrix" %in% class(counts))
shape <- attr(counts,"Dim")
values <- attr(counts,"x"); indices <- attr(counts,"i"); pointer <- attr(counts,"p")
stopifnot(length(shape)==2, is.numeric(values), is.integer(indices), is.integer(pointer))
stopifnot(length(indices)==length(values), length(pointer)==shape[2]+1,
          pointer[1]==0, tail(pointer,1)==length(values), all(diff(pointer)>=0),
          all(indices>=0 & indices<shape[1]), all(is.finite(values)),
          all(values>=0), all(values==floor(values)))
metadata_list <- extract_list(attr(sce,"colData"))
stopifnot(all(vapply(metadata_list,length,integer(1))==shape[2]))
metadata <- as.data.frame(lapply(metadata_list,function(value) {
    stopifnot(is.atomic(value) || is.factor(value)); as.character(value)
}), stringsAsFactors=FALSE, check.names=FALSE)
metadata <- data.frame(cell_position=seq_len(shape[2])-1,metadata,check.names=FALSE)
row_data <- attr(sce,"elementMetadata")
if (is.null(row_data) || is.null(attr(row_data,"listData"))) {
    row_data <- attr(attr(sce,"rowRanges"),"elementMetadata")
}
row_list <- extract_list(row_data)
stopifnot(all(c("ENSEMBL","SYMBOL") %in% names(row_list)),
          length(row_list$ENSEMBL)==shape[1], length(row_list$SYMBOL)==shape[1])
genes <- data.frame(gene_position=seq_len(shape[1])-1,
                    ENSEMBL=as.character(row_list$ENSEMBL),SYMBOL=as.character(row_list$SYMBOL),
                    stringsAsFactors=FALSE,check.names=FALSE)
targets <- c("counts-data-f64.bin","counts-indices-i32.bin","counts-indptr-i32.bin",
             "metadata.csv.gz","genes.csv.gz","r-summary.tsv")
stopifnot(!any(file.exists(file.path(output,targets))))
writeBin(as.double(values),file.path(output,targets[1]),size=8,endian="little")
writeBin(as.integer(indices),file.path(output,targets[2]),size=4,endian="little")
writeBin(as.integer(pointer),file.path(output,targets[3]),size=4,endian="little")
connection <- gzfile(file.path(output,"metadata.csv.gz"),"wt")
write.csv(metadata,connection,row.names=FALSE,na="");close(connection)
connection <- gzfile(file.path(output,"genes.csv.gz"),"wt")
write.csv(genes,connection,row.names=FALSE,na="");close(connection)
summary <- list(r_version=as.character(getRversion()),object_name=candidates[1],
                object_class=paste(class(sce),collapse="|"),sparse_class="dgCMatrix",
                genes=shape[1],cells=shape[2],stored_nonzeros=length(values))
write.table(data.frame(key=names(summary),value=vapply(summary,as.character,character(1))),
            file=file.path(output,"r-summary.tsv"),sep="\t",row.names=FALSE,quote=TRUE)
cat("RAW_KANG_EXPORT_COMPLETE",shape[1],shape[2],length(values),"\n")
