args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 4)
mode <- args[1]; author <- args[2]; out <- args[3]
seed <- as.integer(as.double(args[4]) %% .Machine$integer.max)
file.arg <- grep('^--file=', commandArgs(), value = TRUE)[1]
source(file.path(dirname(sub('^--file=', '', file.arg)), 'helpers.R'))
source(file.path(author, 'code', 'DSSC.R'))
write.matrix <- function(x, name) write.table(x, file.path(out, name), sep = '\t', quote = FALSE, row.names = FALSE, col.names = FALSE)
read.matrix <- function(folder, name) as.matrix(read.table(file.path(folder, name), sep = '\t', header = FALSE))
if (mode == 'prepare') {
  original <- read.matrix(out, 'candidate-bulk.tsv'); reference <- read.matrix(out, 'candidate-reference.tsv')
  keep <- seq_len(nrow(original)); history <- NULL
  folds <- as.integer(strsplit(args[5], ',', fixed = TRUE)[[1]])
  for (iteration in seq_len(nrow(original))) {
    x <- panel_cpm(original[keep, , drop = FALSE]); ref <- panel_cpm(reference[keep, , drop = FALSE])
    bad <- apply(x, 1, var) == 0
    for (f in folds) {
      mask <- native_masks(nrow(x), ncol(x), f, seed)
      for (j in seq_len(f)) {
        masked <- x * (mask != j)
        bad <- bad | (apply(masked, 1, var) == 0)
        stopifnot(all(apply(masked, 2, var) > 0))
      }
    }
    history <- rbind(history, data.frame(iteration = iteration, genes = length(keep), removed = sum(bad)))
    if (!any(bad)) break
    keep <- keep[!bad]
    if (length(keep) < as.integer(args[6])) stop('Insufficient genes with finite native CV support')
  }
  stopifnot(length(keep) >= as.integer(args[6]), !any(bad))
  write.matrix(x, 'bulk.tsv'); write.matrix(ref, 'reference.tsv')
  write.matrix(keep - 1L, 'kept-candidate-positions.tsv')
  write.matrix(colSums(reference[keep, , drop = FALSE]) / colSums(reference), 'within-candidate-reference-mass.tsv')
  write.csv(history, file.path(out, 'support-filter.csv'), row.names = FALSE)
} else {
  input <- args[5]
  x <- read.matrix(input, 'bulk.tsv'); ref <- read.matrix(input, 'reference.tsv')
  rownames(x) <- rownames(ref) <- paste0('g', seq_len(nrow(x)))
  colnames(x) <- paste0('sample', seq_len(ncol(x))); colnames(ref) <- paste0('type', seq_len(ncol(ref)))
  if (mode == 'search') {
    folds <- as.integer(args[6]); maximum <- as.integer(args[7]); tolerance <- as.double(args[8])
    grid <- lapply(args[9:11], function(s) as.double(strsplit(s, ',', fixed = TRUE)[[1]]))
    began <- proc.time()[['elapsed']]
    table <- cross_validation(x, ref, n_folds = folds, seedd = seed, TerCondition = tolerance,
                             lambda1 = grid[[1]], lambda2 = grid[[2]], lambdaC = grid[[3]], max_num = maximum)
    write.csv(table, file.path(out, 'cv.csv'), row.names = FALSE)
    write.csv(data.frame(seconds = proc.time()[['elapsed']] - began, candidates = nrow(table),
                         fits = nrow(table) * folds, folds = folds), file.path(out, 'timing.csv'), row.names = FALSE)
  } else if (mode %in% c('fit', 'trace')) {
    maximum <- as.integer(args[6]); tolerance <- as.double(args[7]); lambda <- as.double(args[8:10])
    ss <- SM(t(x)); sg <- SM(x); stopifnot(all(is.finite(ss)), all(is.finite(sg)))
    caps <- if (mode == 'trace') as.integer(strsplit(args[11], ',', fixed = TRUE)[[1]]) else maximum
    trace <- NULL
    for (cap in caps) {
      began <- proc.time()[['elapsed']]
      result <- DSSC(x, ref, lambda[1], lambda[2], lambda[3], error = tolerance,
                     seedd = seed, Ss = ss, Sg = sg, all_number = cap)
      parts <- objective_parts(x, ref, result$c, result$p, ss, sg, lambda)
      trace <- rbind(trace, data.frame(cap = cap, iterations = result$jump,
        seconds = proc.time()[['elapsed']] - began, total_objective = sum(parts),
        reconstruction = parts[1], reference = parts[2], sample = parts[3], gene = parts[4],
        min_P_sum = min(colSums(result$p)), max_P_sum = max(colSums(result$p))))
    }
    write.csv(trace, file.path(out, 'fit.csv'), row.names = FALSE)
    write.matrix(result$c, 'C.tsv'); write.matrix(result$p, 'P.tsv')
  } else stop('Unknown native stage')
}
writeLines(c(R.version.string, capture.output(sessionInfo())), file.path(out, 'session.txt'))
