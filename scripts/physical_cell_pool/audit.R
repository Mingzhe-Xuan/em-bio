args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("INPUT_DIR OUTPUT_DIR required")
input_dir <- args[[1]]; output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
wells <- unlist(lapply(LETTERS[1:8], function(x) paste0(x, sprintf("%02d", 1:12))))
reports <- list(); genes <- list()
for (plate in c(7L, 8L)) {
  path <- file.path(input_dir, paste0("plate", plate, ".csv"))
  first <- readLines(path, n = 1, warn = FALSE)
  skip <- if (grepl('^"?Pipeline Name', first)) 10L else 0L
  raw <- read.csv(path, skip = skip, check.names = FALSE, stringsAsFactors = FALSE)
  if (!"Gene" %in% names(raw) || !all(wells %in% names(raw))) stop("Gene and all 96 well columns required")
  if (anyDuplicated(names(raw))) stop("Duplicate input columns")
  if (!all(vapply(raw[wells], is.numeric, logical(1)))) stop("Numeric raw well counts required")
  value <- as.matrix(raw[wells])
  if (anyNA(value) || any(!is.finite(value)) || any(value < 0) || any(value != floor(value))) stop("Finite nonnegative integer counts required")
  genes[[as.character(plate)]] <- as.character(raw$Gene)
  reports[[as.character(plate)]] <- data.frame(
    plate = plate, well = wells, nominal_sorted_cells = if (plate == 8L) 2L else 1L,
    total_umi = colSums(value), detected_genes = colSums(value > 0),
    filtered = FALSE, stringsAsFactors = FALSE)
  write.csv(data.frame(plate = plate, genes = nrow(value), wells = ncol(value),
                      duplicate_gene_ids = sum(duplicated(raw$Gene)), preamble_lines_skipped = skip),
            file.path(output_dir, paste0("plate", plate, "-dimensions.csv")), row.names = FALSE)
}
per_well <- do.call(rbind, reports)
write.csv(per_well, file.path(output_dir, "all-wells.csv"), row.names = FALSE)
write.csv(data.frame(gene_ids_identical = identical(genes[[1]], genes[[2]])),
          file.path(output_dir, "gene-alignment.csv"), row.names = FALSE)
meta <- readRDS(file.path(input_dir, "metadata.rds"))
writeLines(c(paste("class", paste(class(meta), collapse = ",")),
             paste("rows", NROW(meta)), paste("columns", NCOL(meta))),
           file.path(output_dir, "metadata-summary.txt"))
if (!is.data.frame(meta)) stop("Expected author metadata data.frame; no arbitrary S4 coercion")
write.csv(data.frame(field = names(meta), class = vapply(meta, function(x) paste(class(x), collapse = ","), character(1))),
          file.path(output_dir, "metadata-fields.csv"), row.names = FALSE)
plate_field <- names(meta)[tolower(names(meta)) == "plate"]
well_field <- names(meta)[tolower(names(meta)) %in% c("well", "wells")]
if (length(plate_field) == 1L) {
  write.csv(as.data.frame(table(as.character(meta[[plate_field]]))),
            file.path(output_dir, "metadata-plate-counts.csv"), row.names = FALSE)
}
matches <- data.frame(plate = c(7L, 8L), metadata_axis_available = FALSE,
                      matched_wells = NA_integer_, duplicate_metadata_wells = NA_integer_)
if (length(plate_field) == 1L && length(well_field) == 1L) {
  label <- sub("^plate-?0*", "", tolower(as.character(meta[[plate_field]])))
  for (i in seq_len(nrow(matches))) {
    observed <- as.character(meta[[well_field]])[label == as.character(matches$plate[[i]])]
    matches$metadata_axis_available[[i]] <- TRUE
    matches$matched_wells[[i]] <- sum(wells %in% observed)
    matches$duplicate_metadata_wells[[i]] <- sum(duplicated(observed))
  }
}
write.csv(matches, file.path(output_dir, "metadata-axis-match.csv"), row.names = FALSE)
writeLines(c("No wells filtered or normalized.",
             "Nominal FACS cell counts are not verified actual occupancy.",
             "No independent latent-state composition truth established.",
             "Metadata/raw alignment and QC/design limitations require review before model fitting."),
           file.path(output_dir, "scope.txt"))
