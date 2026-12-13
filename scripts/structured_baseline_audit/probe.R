# Tiny synthetic contract probes; never reads benchmark data or reports accuracy.
# Original author files are sourced without modification after the caller checks
# configs/structured-baseline-audit-v1.json against the ignored source cache.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
source.root <- args[1]
stopifnot(dir.exists(source.root))
out <- args[2]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
stopifnot(dir.exists(out))
dssc.path <- file.path(source.root, "dssc", "d34e1a2972c3911cc9860798fffca9b0e5be1788", "code", "DSSC.R")
cscd.path <- file.path(source.root, "cscd", "0d952d128e0fa20bd7244ba44a7fc401b392c265", "R", "CSCD.R")
help.path <- file.path(dirname(dssc.path), "function_help.R")
stopifnot(file.exists(dssc.path), file.exists(cscd.path), file.exists(help.path))

records <- data.frame(id = character(), passed = logical(), required = logical(),
                      observation = character(), scope = character())
record <- function(id, passed, observation, scope, required = TRUE) {
  records <<- rbind(records, data.frame(id = id, passed = isTRUE(passed),
                                      required = required, observation = observation, scope = scope))
  write.csv(records, file.path(out, "checks.csv"), row.names = FALSE)
  if (required && !isTRUE(passed)) stop(paste("Audit expectation failed:", id))
}
package.names <- c("Biobase", "nlshrink", "limSolve", "BisqueRNA", "Seurat",
                   "MAST", "corpcor", "R6", "linseed")
packages <- data.frame(package = package.names, version = vapply(package.names, function(p) {
  tryCatch(as.character(utils::packageVersion(p)), error = function(e) "ABSENT")
}, character(1)))
write.csv(packages, file.path(out, "package-availability.csv"), row.names = FALSE)
writeLines(c(R.version.string, capture.output(sessionInfo())), file.path(out, "session-info.txt"))

dssc <- new.env(parent = globalenv())
sys.source(dssc.path, envir = dssc)
single <- matrix(c(3, 7, 2, 8, 4, 6, 1, 5), ncol = 1)
sg.single <- suppressWarnings(dssc$SM(single))
record("dssc_single_query_gene_similarity", !any(is.finite(sg.single)),
       paste("finite entries", sum(is.finite(sg.single)), "of", length(sg.single)),
       "Unmodified author SM on an eight-gene one-bulk fixture")
single.shape <- tryCatch({dssc$NORM(matrix(1:6, ncol = 1)); "NO_ERROR"},
                         error = function(e) conditionMessage(e))
record("dssc_single_column_initializer", single.shape != "NO_ERROR", single.shape,
       "Unmodified author NORM; diag(scalar sum) creates a larger matrix")

set.seed(19)
reference <- matrix(runif(24, 0.2, 2), nrow = 8, ncol = 3)
colnames(reference) <- c("A", "B", "C")
proportions <- matrix(runif(18, 0.1, 1), nrow = 3, ncol = 6)
proportions <- sweep(proportions, 2, colSums(proportions), "/")
bulk <- reference %*% proportions
rownames(reference) <- rownames(bulk) <- paste0("g", 1:8)
colnames(bulk) <- paste0("sample", 1:6)
sg <- dssc$SM(bulk)
ss <- dssc$SM(t(bulk))
record("dssc_batch_similarity", all(is.finite(sg)) && all(is.finite(ss)),
       "Both similarity matrices are finite for six synthetic bulks", "Unmodified author SM")
fit <- dssc$DSSC(bulk, reference, lambda1 = 0.001, lambda2 = 0.001, lambdaC = 1,
                 Ss = ss, Sg = sg)
record("dssc_batch_core", all(is.finite(fit$c)) && all(is.finite(fit$p)) &&
         all(fit$c >= 0) && all(fit$p >= 0) && identical(dim(fit$p), c(3L, 6L)),
       paste("iterations", fit$jump, "column sum range", paste(signif(range(colSums(fit$p)), 6), collapse = " / ")),
       "Unmodified author DSSC default 500-iteration cap on eight genes, three types, six bulks")
normalized <- dssc$SumEqual_1(fit$p)
record("dssc_author_proportion_normalizer", max(abs(colSums(normalized) - 1)) < 1e-12,
       "Author SumEqual_1 produces unit-sum columns", "Explicit author postprocessing, not silently normalized core output")
q <- sweep(fit$p, 1, colSums(fit$c), "*")
q <- sweep(q, 2, colSums(q), "/")
scales <- c(0.2, 2, 7)
c2 <- sweep(fit$c, 2, scales, "*")
p2 <- sweep(fit$p, 1, scales, "/")
q2 <- sweep(p2, 1, colSums(c2), "*")
q2 <- sweep(q2, 2, colSums(q2), "/")
record("dssc_reconstructed_rna_mass", max(abs(q - q2)) < 1e-12 &&
         max(abs(colSums(q) - 1)) < 1e-12,
       "C/P component rescaling leaves reconstructed RNA shares unchanged",
       "Algebraic readout identity; not an implemented or scored benchmark adapter")

helper <- parse(help.path)
row.def <- Filter(function(e) is.call(e) && identical(e[[1]], as.name("<-")) &&
                    identical(e[[2]], as.name("Row_label")), as.list(helper))
stopifnot(length(row.def) == 1L)
eval(row.def[[1]], envir = dssc)
labels <- dssc$Row_label(reference[, c(3, 1, 2)], reference, leastnum = 3)
record("dssc_source_only_type_alignment", identical(as.character(labels), c("C", "A", "B")),
       paste(labels, collapse = ","), "Unmodified author Row_label using only reference profiles")
set.seed(23)
reference.six <- matrix(runif(48, 0.1, 3), nrow = 8, ncol = 6)
colnames(reference.six) <- LETTERS[1:6]
order.six <- c(6, 3, 1, 5, 2, 4)
labels.six <- dssc$Row_label(reference.six[, order.six], reference.six, leastnum = 3)
record("dssc_six_type_source_alignment", identical(as.character(labels.six), LETTERS[order.six]),
       paste("expected", paste(LETTERS[order.six], collapse = ","),
             "observed", paste(labels.six, collapse = ",")),
       "Native six-type helper capability finding; retain the failed equal-maximum case",
       required = FALSE)
reference.noisy <- reference.six[, order.six] + matrix(seq_len(48)^2, 8, 6) * 1e-6
labels.noisy <- dssc$Row_label(reference.noisy, reference.six, leastnum = 3)
record("dssc_six_type_unique_max_control", identical(as.character(labels.noisy), LETTERS[order.six]),
       paste(labels.noisy, collapse = ","),
       "Separate positive control with nonidentical profiles and a unique maximum correlation")
record("dssc_core_cv_label_contract", !any(c("truth", "P", "groundtruth") %in%
         c(names(formals(dssc$DSSC)), names(formals(dssc$cross_validation)))),
       paste("CV arguments:", paste(names(formals(dssc$cross_validation)), collapse = ",")),
       "Source/API inspection; full CV grid is not executed")

cscd <- new.env(parent = globalenv())
sys.source(cscd.path, envir = cscd)
statements <- as.list(body(cscd$CSCD))
transform <- Filter(function(e) is.call(e) && identical(e[[1]], as.name("<-")) &&
                      identical(e[[2]], as.name("X.star.multiv")), statements)
stopifnot(length(transform) == 1L)
transform.one <- function(x) {
  env <- new.env(parent = globalenv())
  env$X <- x
  env$Y <- matrix(seq_len(32), nrow = 8, ncol = 4)
  env$n.sc.individuals <- 4
  env$cov.Y.sqrt.multiv.bisque <- cscd$DB_sqrtm(diag(seq_len(8)))
  env$cov.X.inv.sqrt <- cscd$DB_sqrtm(diag(seq_len(8) + 1))
  eval(transform[[1]], envir = env)
  list(value = env$X.star.multiv, reference.mean = rowMeans(env$Y))
}
a <- transform.one(single)
b <- transform.one(single[8:1, , drop = FALSE] * 13)
record("cscd_single_query_centering", max(abs(a$value[, 1] - a$reference.mean)) < 1e-12 &&
         max(abs(a$value - b$value)) < 1e-12,
       "Two different single queries map to the same reference mean",
       "Exact author transform assignment with finite toy covariance factors; not a full CSCD fit")
batch.a <- transform.one(bulk)
bulk.changed <- bulk
bulk.changed[, 1] <- rev(bulk[, 1]) * 2
batch.b <- transform.one(bulk.changed)
record("cscd_batch_transform_retains_query_variation", max(abs(batch.a$value - batch.b$value)) > 1e-6,
       "The same author assignment retains nontrivial variation with multiple bulks",
       "Toy covariance factors; full covariance estimator and marker pipeline not executed")
single.cov <- stats::cov(t(single))
record("single_query_sample_covariance", !any(is.finite(single.cov)),
       "Base R sample covariance is undefined for one observation",
       "Statistical boundary check, not native nlshrink execution")

row.normalized <- single / rowSums(single)
record("linseed_single_query_geometry", all(row.normalized == 1) &&
         sum(svd(row.normalized)$d > 1e-12) == 1,
       "Every gene collapses to the same one-coordinate point",
       "Exact constructor row normalization and base-R rank check; not full Linseed execution")

stopifnot(all(records$passed[records$required]))
cat("REQUIRED_CHECKS_PASS", sum(records$required),
    "CAPABILITY_FINDINGS", sum(!records$required),
    "FAILED_CAPABILITIES", sum(!records$required & !records$passed), "\n")
