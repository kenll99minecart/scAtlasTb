suppressPackageStartupMessages({
  library(scDblFinder)
  library(SingleCellExperiment)
})

build_parameter_object <- function(specification, namespace) {
  if (is.character(specification)) {
    specification <- list(type = specification)
  }
  parameter_type <- specification$type
  specification$type <- NULL
  constructor <- getExportedValue(namespace, parameter_type)
  do.call(constructor, specification)
}

load_processing_function <- function(processing) {
  if (!is.character(processing) || length(processing) != 1 || !file.exists(processing)) {
    return(processing)
  }
  environment <- new.env(parent = globalenv())
  sys.source(processing, envir = environment)
  environment$scdblfinder_processing
}

load_clustcor_matrix <- function(clustcor) {
  if (!is.character(clustcor) || length(clustcor) != 1 || !file.exists(clustcor)) {
    return(clustcor)
  }
  as.matrix(read.delim(clustcor, row.names = 1, check.names = FALSE))
}

extract_scores <- function(result, barcodes, return_type) {
  if (return_type == 'scores') {
    scores <- as.data.frame(result)
  } else if (return_type %in% c('sce', 'full')) {
    scores <- as.data.frame(colData(result))
  } else {
    scores <- as.data.frame(result)
  }

  if ('type' %in% names(scores)) {
    scores <- scores[which(scores$type == 'real'), , drop = FALSE]
  }
  if (!'score' %in% names(scores) && 'scDblFinder.score' %in% names(scores)) {
    scores$score <- scores$scDblFinder.score
    scores$class <- scores$scDblFinder.class
  }

  result_barcodes <- rownames(scores)
  positions <- match(barcodes, result_barcodes)
  data.frame(
    barcode = barcodes,
    scdblfinder_score = as.numeric(scores$score[positions]),
    scdblfinder_prediction = as.character(scores$class[positions]) == 'doublet',
    stringsAsFactors = FALSE
  )
}

arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) != 6) {
  stop('Usage: scdblfinder.R counts.mtx genes.tsv metadata.tsv parameters.json seed output.tsv')
}

counts <- Matrix::readMM(arguments[1])
genes <- readLines(arguments[2])
metadata <- read.delim(
  arguments[3],
  check.names = FALSE,
  colClasses = 'character',
  na.strings = 'NA',
  quote = '"'
)
parameters <- jsonlite::fromJSON(arguments[4], simplifyVector = TRUE)
set.seed(as.integer(arguments[5]))
output_file <- arguments[6]

barcodes <- metadata[[1]]
dimnames(counts) <- list(genes, barcodes)
sce <- SingleCellExperiment(
  assays = list(counts = counts),
  colData = data.frame(row.names = barcodes)
)

if (!is.null(parameters$BNPARAM)) {
  parameters$BNPARAM <- build_parameter_object(parameters$BNPARAM, 'BiocNeighbors')
}
if (!is.null(parameters$BPPARAM)) {
  parameters$BPPARAM <- build_parameter_object(parameters$BPPARAM, 'BiocParallel')
}
if (!is.null(parameters$processing)) {
  parameters$processing <- load_processing_function(parameters$processing)
}
if (!is.null(parameters$clustCor)) {
  parameters$clustCor <- load_clustcor_matrix(parameters$clustCor)
}

result <- do.call(scDblFinder, c(list(sce = sce), parameters))
scores <- extract_scores(result, barcodes, parameters[['returnType']])
write.table(
  scores,
  output_file,
  sep = '\t',
  quote = FALSE,
  row.names = FALSE,
  na = 'NA'
)
