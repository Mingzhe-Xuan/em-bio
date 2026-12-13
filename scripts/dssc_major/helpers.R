# Wrapper helpers only; the pinned upstream update/CV functions stay unchanged.
assignment <- function(cost) {
  n <- nrow(cost)
  stopifnot(n == ncol(cost), all(is.finite(cost)))
  u <- numeric(n); v <- numeric(n + 1L); p <- integer(n + 1L); way <- integer(n + 1L)
  for (i in seq_len(n)) {
    p[1] <- i; j0 <- 1L; minv <- rep(Inf, n + 1L); used <- rep(FALSE, n + 1L)
    repeat {
      used[j0] <- TRUE; i0 <- p[j0]; delta <- Inf; j1 <- 0L
      for (j in 2:(n + 1L)) if (!used[j]) {
        cur <- cost[i0, j - 1L] - u[i0] - v[j]
        if (cur < minv[j]) { minv[j] <- cur; way[j] <- j0 }
        if (minv[j] < delta) { delta <- minv[j]; j1 <- j }
      }
      stopifnot(is.finite(delta), j1 > 0L)
      for (j in seq_len(n + 1L)) {
        if (used[j]) { u[p[j]] <- u[p[j]] + delta; v[j] <- v[j] - delta }
        else minv[j] <- minv[j] - delta
      }
      j0 <- j1
      if (p[j0] == 0L) break
    }
    repeat {
      j1 <- way[j0]; p[j0] <- p[j1]; j0 <- j1
      if (j0 == 1L) break
    }
  }
  result <- integer(n)
  for (j in 2:(n + 1L)) result[p[j]] <- j - 1L
  result
}
Row_label <- function(result_c, C_ref, leastnum) {
  score <- cor(result_c, C_ref)
  colnames(C_ref)[assignment(-score)]
}
getPearsonRMSE <- function(RESULTS, P) {
  if (!is.null(rownames(RESULTS)) && !is.null(rownames(P))) P <- P[rownames(RESULTS), , drop = FALSE]
  if (!is.null(colnames(RESULTS)) && !is.null(colnames(P))) P <- P[, colnames(RESULTS), drop = FALSE]
  observed <- round(as.vector(RESULTS), 3); predicted <- round(as.vector(P), 3)
  data.frame(RMSE = round(sqrt(mean((observed - predicted)^2)), 4), Pearson = round(cor(observed, predicted), 4))
}
native_masks <- function(g, n, folds, seed) {
  set.seed(seed)
  # Literal upstream construction, including R's recycling for nondivisible sizes.
  vec <- vector()
  for (i in seq_len(folds)) vec <- c(vec, rep(i, g * n / folds))
  answer <- suppressWarnings(matrix(sample(vec), nrow = g))
  stopifnot(identical(dim(answer), c(as.integer(g), as.integer(n))))
  answer
}
panel_cpm <- function(x) {
  stopifnot(all(colSums(x) > 0))
  sweep(x, 2, colSums(x), '/') * 1e6
}
objective_parts <- function(x, ref, c, p, ss, sg, lambda) {
  c(reconstruction = sum((x - c %*% p)^2), reference = lambda[3] * sum((c - ref)^2),
    sample = lambda[1] * sum((ss - t(p) %*% p)^2), gene = lambda[2] * sum((sg - c %*% t(c))^2))
}
