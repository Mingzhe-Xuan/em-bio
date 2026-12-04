# Inspect immutable source objects; do not normalize, impute, or fit them.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
input <- args[1]; output <- args[2]
stopifnot(!dir.exists(output)); dir.create(output, recursive=TRUE)
x <- if (grepl("\\.rds$", input, ignore.case=TRUE)) readRDS(input) else
  read.csv(input, row.names=1, check.names=FALSE, stringsAsFactors=FALSE)
summary <- list(r_version=as.character(getRversion()), object_class=paste(class(x),collapse="|"),
                object_type=typeof(x), object_length=length(x), supported=FALSE)
write_axis <- function(values, name) {
  if (is.null(values)) values <- character()
  write.table(data.frame(value=as.character(values)), file=file.path(output,name),
              sep="\t", row.names=FALSE, quote=TRUE)
}
if ((is.matrix(x) && is.numeric(x)) ||
    (is.data.frame(x) && all(vapply(x,is.numeric,logical(1))))) {
  values <- as.matrix(x); finite <- is.finite(values); observed <- values[finite]
  summary$supported <- TRUE; summary$kind <- "numeric_matrix"
  summary$nrow <- nrow(values); summary$ncol <- ncol(values)
  summary$nonfinite <- sum(!finite); summary$negative <- sum(observed<0)
  summary$minimum <- if (length(observed)) min(observed) else NA_real_
  summary$maximum <- if (length(observed)) max(observed) else NA_real_
  summary$noninteger_fraction <- if (length(observed)) mean(abs(observed-round(observed))>1e-8) else NA_real_
  for (axis in c("row","column")) {
    totals <- if (axis=="row") rowSums(values) else colSums(values)
    ok <- length(totals)>0 && all(is.finite(totals))
    summary[[paste0(axis,"_total_min")]] <- if (ok) min(totals) else NA_real_
    summary[[paste0(axis,"_total_max")]] <- if (ok) max(totals) else NA_real_
  }
  write_axis(rownames(values),"rows.tsv"); write_axis(colnames(values),"columns.tsv")
} else if (is.data.frame(x) && identical(names(x),c("sample","pure_cell_type")) &&
           all(vapply(x,function(v) is.character(v) || is.factor(v),logical(1)))) {
  summary$supported <- TRUE; summary$kind <- "label_table"
  summary$label_id_field <- "sample"; summary$label_value_field <- "pure_cell_type"
  summary$label_rows <- nrow(x)
  summary$missing_label_ids <- sum(is.na(x$sample) | !nzchar(trimws(as.character(x$sample))))
  summary$missing_label_values <- sum(is.na(x$pure_cell_type) | !nzchar(trimws(as.character(x$pure_cell_type))))
  write_axis(as.character(x$pure_cell_type),"labels.tsv"); write_axis(as.character(x$sample),"names.tsv")
} else if ((is.atomic(x) || is.factor(x)) && is.null(dim(x))) {
  summary$supported <- TRUE; summary$kind <- "label_vector"
  summary$missing_label_values <- sum(is.na(x) | !nzchar(trimws(as.character(x))))
  summary$missing_label_ids <- if (is.null(names(x))) length(x) else sum(is.na(names(x)) | !nzchar(trimws(names(x))))
  write_axis(as.character(x),"labels.tsv"); write_axis(names(x),"names.tsv")
} else {
  summary$kind <- "unsupported_object"
  write_axis(names(x),"object_names.tsv")
}
write.table(data.frame(key=names(summary),value=vapply(summary,as.character,character(1))),
            file=file.path(output,"summary.tsv"),sep="\t",row.names=FALSE,quote=TRUE)
cat("INSPECTED_RESOURCE",basename(input),summary$kind,"R",as.character(getRversion()),"\n")
