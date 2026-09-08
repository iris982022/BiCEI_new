#!/usr/bin/env Rscript
# Run from the repository root. No clusterProfiler/network/cohort data needed.
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(pheatmap)
})
source("Enrichment-Analysis/gsea_helpers.R")
out <- tempfile("bicei-enrichment-test-")
dir.create(out)

expect_error <- function(expr) {
  caught <- tryCatch({force(expr); FALSE}, error = function(e) TRUE)
  stopifnot(caught)
}

stopifnot(declared_sample_split(data.frame(x = 1)) == "not_recorded_in_input")
stopifnot(declared_sample_split(data.frame(sample_split = c("test", "test"))) == "test")
stopifnot(declared_sample_split(data.frame(sample_split = c("val", "validation"))) == "val")
stopifnot(declared_sample_split(data.frame(sample_split = c("test", NA))) == "incompletely_recorded_in_input")
expect_error(declared_sample_split(data.frame(sample_split = c("train", "test"))))
expect_error(declared_sample_split(data.frame(sample_split = "unknown")))

sparse <- data.frame(term = c("A", "B"), gene = c("X", "Y"), NES = c(1.5, -1.6), q = .01)
stopifnot(draw_nes_heatmap(sparse, "term", "NES", "gene", "Sparse", file.path(out, "sparse.pdf")))
mat <- readr::read_tsv(file.path(out, "sparse.pdf.matrix.tsv"), show_col_types = FALSE)
stopifnot(sum(is.na(mat)) == 2L, identical(sort(na.omit(c(mat$X, mat$Y))), c(-1.6, 1.5)))
audit <- readr::read_tsv(file.path(out, "sparse.pdf.display.tsv"), show_col_types = FALSE)
stopifnot(all(grepl("nonfinite", audit$clustering)))

dense <- expand.grid(term = c("A", "B", "C"), gene = c("X", "Y", "Z"))
dense$NES <- c(-2, .1, 1.5, 1, -.2, 2, 3, -1, .3)
stopifnot(draw_nes_heatmap(dense, "term", "NES", "gene", "Dense", file.path(out, "dense.pdf")))
audit <- readr::read_tsv(file.path(out, "dense.pdf.display.tsv"), show_col_types = FALSE)
stopifnot(all(audit$clustering == "ward.D2"))
single <- data.frame(term = "A", gene = "X", NES = 0)
stopifnot(draw_nes_heatmap(single, "term", "NES", "gene", "Single", file.path(out, "single.pdf")))
filtered <- sparse
filtered$q <- c(.01, .5)
stopifnot(draw_nes_heatmap(filtered, "term", "NES", "gene", "Filtered", file.path(out, "filtered.pdf"),
                         significance_filter = function(d) d[d$q < .05, ]))
stopifnot(!draw_nes_heatmap(sparse[FALSE, ], "term", "NES", "gene", "Empty", file.path(out, "empty.pdf")))
# Long labels may share a truncated prefix without becoming duplicate row names.
long <- sparse
long$term <- paste0(strrep("a", 75), c("A", "B"))
stopifnot(draw_nes_heatmap(long, "term", "NES", "gene", "Labels", file.path(out, "labels.pdf")))
stopifnot(all(file.info(list.files(out, pattern = "\\.pdf$", full.names = TRUE))$size > 0))
unlink(out, recursive = TRUE)
cat("Enrichment helper checks passed: split declarations, sparse/dense/single/filtered/empty matrices, long labels.\n")
