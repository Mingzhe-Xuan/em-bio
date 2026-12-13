# Task wrapper only: the pinned DSSC core and cross_validation are unmodified.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 11L)
author <- args[1]; out <- args[2]; seed <- as.integer(as.double(args[3]) %% .Machine$integer.max)
nfolds <- as.integer(args[4]); cv.max <- as.integer(args[5]); cv.tol <- as.double(args[6])
final.max <- as.integer(args[7]); final.tol <- as.double(args[8])
grid <- lapply(args[9:11], function(value) as.double(strsplit(value, ',', fixed = TRUE)[[1]]))
source(file.path(author, 'code', 'DSSC.R'))
bulk <- as.matrix(read.table(file.path(out, 'queries.tsv'), sep = '\t', header = FALSE))
reference <- as.matrix(read.table(file.path(out, 'reference.tsv'), sep = '\t', header = FALSE))
rownames(bulk) <- rownames(reference) <- paste0('g', seq_len(nrow(bulk)))
colnames(reference) <- paste0('type', seq_len(ncol(reference)))
colnames(bulk) <- paste0('sample', seq_len(ncol(bulk)))
stopifnot(ncol(reference) <= 6, ncol(reference) >= 2, ncol(bulk) >= 2,
          (length(bulk) %% nfolds) == 0L)

# Explicit source-only auxiliary adaptation: exact assignment avoids the
# original helper's tied-correlation indexing bug. No query labels are read.
permutations <- function(v) {
  if (length(v) == 1L) return(matrix(v, nrow = 1L))
  do.call(rbind, lapply(seq_along(v), function(i) cbind(v[i], permutations(v[-i]))))
}
Row_label <- function(result_c, C_ref, leastnum) {
  similarity <- cor(result_c, C_ref)
  stopifnot(all(is.finite(similarity)))
  choices <- permutations(seq_len(ncol(C_ref)))
  values <- apply(choices, 1, function(order) sum(similarity[cbind(seq_len(nrow(similarity)), order)]))
  colnames(C_ref)[choices[which.max(values), ]]
}
# Same four-decimal RMSE/Pearson auxiliary scores as author getPearsonRMSE;
# base R avoids importing the large simulation/preprocessing dependency chain.
getPearsonRMSE <- function(RESULTS, P) {
  if (!is.null(rownames(RESULTS)) && !is.null(rownames(P))) P <- P[rownames(RESULTS), , drop = FALSE]
  if (!is.null(colnames(RESULTS)) && !is.null(colnames(P))) P <- P[, colnames(RESULTS), drop = FALSE]
  observed <- round(as.vector(as.matrix(RESULTS)), 3)
  predicted <- round(as.vector(as.matrix(P)), 3)
  data.frame(RMSE = round(sqrt(mean((observed - predicted)^2)), 4),
             Pearson = round(cor(observed, predicted), 4))
}
start <- proc.time()[['elapsed']]
set.seed(seed)
mask.ids <- matrix(sample(rep(seq_len(nfolds), each = length(bulk) / nfolds)), nrow = nrow(bulk))
mask.checks <- do.call(rbind, lapply(seq_len(nfolds), function(i) {
  masked <- bulk * (mask.ids != i)
  data.frame(mask = i, zero_gene_rows = sum(rowSums(masked) == 0),
             nonfinite_gene_similarity = sum(!is.finite(suppressWarnings(SM(masked)))),
             nonfinite_sample_similarity = sum(!is.finite(suppressWarnings(SM(t(masked))))))
}))
write.csv(mask.checks, file.path(out, 'mask-diagnostics.csv'), row.names = FALSE)
stopifnot(all(mask.checks$nonfinite_gene_similarity == 0), all(mask.checks$nonfinite_sample_similarity == 0))
table <- cross_validation(bulk, reference, n_folds = nfolds, seedd = seed,
                          TerCondition = cv.tol, lambda1 = grid[[1]],
                          lambda2 = grid[[2]], lambdaC = grid[[3]], max_num = cv.max)
cv.seconds <- proc.time()[['elapsed']] - start
write.csv(table, file.path(out, 'cv.csv'), row.names = FALSE)
stopifnot(all(is.finite(table$PCC.C)))
choice <- which.max(table$PCC.C)
ss <- SM(t(bulk)); sg <- SM(bulk)
stopifnot(all(is.finite(ss)), all(is.finite(sg)))
start <- proc.time()[['elapsed']]
result <- DSSC(bulk, reference, table$lambda1[choice], table$lambda2[choice],
               table$lambdaC[choice], error = final.tol, seedd = seed,
               Ss = ss, Sg = sg, all_number = final.max)
fit.seconds <- proc.time()[['elapsed']] - start
stopifnot(all(is.finite(result$c)), all(is.finite(result$p)))
write.table(result$c, file.path(out, 'C.tsv'), sep = '\t', quote = FALSE, row.names = FALSE, col.names = FALSE)
write.table(result$p, file.path(out, 'P.tsv'), sep = '\t', quote = FALSE, row.names = FALSE, col.names = FALSE)
write.table(SumEqual_1(result$p), file.path(out, 'P-author-normalized.tsv'), sep = '\t', quote = FALSE, row.names = FALSE, col.names = FALSE)
write.csv(data.frame(iterations = result$jump, cv_seconds = cv.seconds,
                     final_fit_seconds = fit.seconds, lambda1 = table$lambda1[choice],
                     lambda2 = table$lambda2[choice], lambdaC = table$lambdaC[choice],
                     cv_candidates = nrow(table), cv_fits = nrow(table) * nfolds,
                     min_raw_P_sum = min(colSums(result$p)), max_raw_P_sum = max(colSums(result$p))),
          file.path(out, 'fit-summary.csv'), row.names = FALSE)
writeLines(c(R.version.string, capture.output(sessionInfo())), file.path(out, 'R-session.txt'))
