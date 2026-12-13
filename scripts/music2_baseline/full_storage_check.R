# Compare full native returns at identical inputs and fixed RNG seeds.
args <- commandArgs(TRUE)
stopifnot(length(args)==5,nzchar(Sys.getenv("SLURM_JOB_ID")))
.libPaths(c(args[5],.libPaths()));library(jsonlite)
paths <- args[1:3];names(paths)<-c("triplet","compressed","dense")
inputs <- c("reference.mtx","queries.tsv","types.tsv","donors.tsv","ids.tsv","roles.tsv")
sha <- function(path)strsplit(system2("sha256sum",shQuote(path),stdout=TRUE)," ")[[1]][1]
hashes <- vapply(inputs,function(name)sha(file.path(paths[1],name)),"")
original <- readRDS(file.path(paths[1],"native-result.rds"))
ids <- readLines(file.path(paths[1],"output-ids.txt"))
checks <- list()
for(label in names(paths)[-1]){
 path <- paths[[label]]
 observed <- vapply(inputs,function(name)sha(file.path(path,name)),"")
 stopifnot(identical(hashes,observed),identical(ids,readLines(file.path(path,"output-ids.txt"))))
 candidate <- readRDS(file.path(path,"native-result.rds"))
 stopifnot(identical(original$convergence,candidate$convergence),
           identical(original$id.not.converge,candidate$id.not.converge),
           identical(original$DE.genes,candidate$DE.genes),
           identical(original$n.iter,candidate$n.iter),
           isTRUE(all.equal(original,candidate,tolerance=1e-12)))
 difference <- max(abs(original$Est.prop-candidate$Est.prop))
 stopifnot(is.finite(difference),difference<1e-12)
 checks[[label]] <- list(all_input_sha256_identical=TRUE,full_native_return_equal=TRUE,
                         maximum_cell_fraction_difference=difference,
                         convergence_identical=TRUE,iterations_and_DE_fields_identical=TRUE)
}
stopifnot(!file.exists(args[4]))
write_json(list(complete=TRUE,checks=checks,original_native_convergence=original$convergence,
               input_sha256=as.list(hashes),interpretation="Representation equivalence, not accuracy evaluation"),
           args[4],auto_unbox=TRUE,pretty=TRUE)
