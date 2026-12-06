# Read only concrete stored slots; S4 superclass predicates can load old packages.
raw_list <- function(value) {
    if (typeof(value)=="list") return(value)
    result <- attr(value,"listData")
    stopifnot(typeof(result)=="list")
    result
}

raw_assays <- function(value) {
    data <- attr(value,"data")
    if (typeof(data)=="NULL") {
        storage <- attr(value,".xData")
        stopifnot(typeof(storage)=="environment",exists("data",envir=storage,inherits=FALSE))
        data <- get("data",envir=storage,inherits=FALSE)
    }
    raw_list(data)
}

raw_gene_metadata <- function(candidates) {
    rows <- lapply(candidates,function(value) attr(value,"listData"))
    valid <- vapply(rows,function(value) typeof(value)=="list" && all(c("ENSEMBL","SYMBOL") %in% names(value)),logical(1))
    rows <- rows[valid]
    stopifnot(length(rows)>0)
    if (length(rows)>1) stopifnot(all(vapply(rows[-1],function(value) identical(value,rows[[1]]),logical(1))))
    rows[[1]]
}
