# Compatibility caller only. The pinned author R source is sourced without edits.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 8)
read_numeric <- function(path) as.matrix(read.table(path, header = FALSE, sep = "\t", colClasses = "numeric"))
counts <- read_numeric(args[2])
profiles <- read_numeric(args[3])
sizes <- as.numeric(read_numeric(args[4]))
iterations <- as.integer(args[6])
stopping <- as.numeric(args[7])
neutral_beta <- as.numeric(args[8])
stopifnot(ncol(counts) == nrow(profiles), ncol(profiles) == length(sizes))
author <- new.env(parent = baseenv())
sys.source(args[1], envir = author)
stopifnot(is.function(author$EM_deconv))
fractions <- matrix(NA_real_, nrow(counts), ncol(profiles))
# The released wrapper calls the author core separately for each library.
# These neutral arrays satisfy its mandatory DNAm arguments; omega=0 removes
# their contribution. They are compatibility inputs, never biological evidence.
for (i in seq_len(nrow(counts))) {
  result <- author$EM_deconv(
    Y = matrix(neutral_beta, 2, 1), D_ng = matrix(1, 2, 1),
    Y_ref = matrix(neutral_beta, 2, ncol(profiles)), D_ng_ref = matrix(1, 2, ncol(profiles)),
    my_pi = matrix(neutral_beta, 2, ncol(profiles)),
    bulk_rna = matrix(counts[i, ], ncol = 1), ref_rna = profiles,
    omega = 0, num_iterations = iterations, stopping = stopping,
    verbose = FALSE, cell_size = sizes)
  fractions[i, ] <- result$theta
}
write.table(fractions, file = args[5], row.names = FALSE, col.names = FALSE, quote = FALSE, sep = "\t")
cat("R_VERSION", as.character(getRversion()), "PLATFORM", R.version$platform, "\n")
