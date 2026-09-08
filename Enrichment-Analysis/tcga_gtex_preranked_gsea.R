#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(tidyverse)
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(pheatmap)
})

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg[[1]])))
source(file.path(script_dir, "gsea_helpers.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop(
    "Usage: Rscript tcga_gtex_preranked_gsea.R ",
    "<ratio.source.site.long.tsv[.gz]> <output_dir>",
    call. = FALSE
  )
}

beta_file <- args[[1]]
output_dir <- args[[2]]

seed <- 42L
minimum_ranked_genes <- 20L
minimum_gene_set_size <- 5L
maximum_gene_set_size <- 1000L
plot_adjusted_p_cutoff <- 0.05
top_terms_per_heatmap <- 25L
mode_order <- c("knockout", "mean", "znegone")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(output_dir, "ranked_targets"), showWarnings = FALSE)
dir.create(file.path(output_dir, "enrichment_tables"), showWarnings = FALSE)
dir.create(file.path(output_dir, "heatmaps"), showWarnings = FALSE)

raw_beta <- readr::read_tsv(beta_file, show_col_types = FALSE)
input_sample_split <- declared_sample_split(raw_beta)
assert_columns(
  raw_beta,
  c("group_name", "gene_name", "target_gene", "beta", "perturb_mode"),
  "Source-level perturbation table"
)

if ("metric" %in% colnames(raw_beta)) {
  metrics <- unique(tolower(clean_text(raw_beta$metric)))
  metrics <- metrics[metrics != ""]
  if (!identical(metrics, "ratio")) {
    stop("TCGA-GTEx enrichment requires editing-ratio beta values only.", call. = FALSE)
  }
}

source_labels <- toupper(clean_text(raw_beta$group_name))
source_labels[source_labels == "GTEX"] <- "GTEx"
source_labels[source_labels == "TCGA"] <- "TCGA"
if (!setequal(unique(source_labels), c("TCGA", "GTEx"))) {
  stop(
    "The table must contain exactly the source groups TCGA and GTEx. ",
    "Generate it with --group_mode source and record the selected sample split.",
    call. = FALSE
  )
}

site_column <- if ("target_site" %in% colnames(raw_beta)) "target_site" else NULL
gene_beta <- raw_beta |>
  dplyr::transmute(
    source = source_labels,
    Mode = tolower(clean_text(.data$perturb_mode)),
    E_gene = clean_text(.data$gene_name),
    I_gene = clean_text(.data$target_gene),
    site = if (is.null(site_column)) NA_character_ else clean_text(.data[[site_column]]),
    beta = as.numeric(.data$beta)
  ) |>
  dplyr::filter(
    .data$source %in% c("TCGA", "GTEx"),
    .data$Mode %in% mode_order,
    .data$E_gene != "",
    .data$I_gene != "",
    is.finite(.data$beta)
  ) |>
  dplyr::group_by(.data$Mode, .data$source, .data$E_gene, .data$I_gene) |>
  dplyr::slice_max(abs(.data$beta), n = 1, with_ties = FALSE) |>
  dplyr::ungroup() |>
  dplyr::transmute(
    .data$Mode,
    .data$source,
    .data$E_gene,
    .data$I_gene,
    beta = .data$beta,
    n_sites = 1L
  )

if (!setequal(unique(gene_beta$Mode), mode_order)) {
  stop(
    "All three perturbation modes are required: knockout, mean, and znegone.",
    call. = FALSE
  )
}

enrichment_results <- list()
rank_mappings <- list()
failures <- list()

analysis_keys <- gene_beta |>
  dplyr::distinct(.data$Mode, .data$source, .data$E_gene) |>
  dplyr::arrange(factor(.data$Mode, levels = mode_order), .data$source, .data$E_gene)

for (index in seq_len(nrow(analysis_keys))) {
  key <- analysis_keys[index, ]
  mode <- key$Mode[[1]]
  source_name <- key$source[[1]]
  e_gene <- key$E_gene[[1]]

  rank_result <- build_entrez_rank(
    gene_beta |>
      dplyr::filter(
        .data$Mode == mode,
        .data$source == source_name,
        .data$E_gene == e_gene
      ) |>
      dplyr::transmute(SYMBOL = .data$I_gene, beta = .data$beta, n_sites = .data$n_sites),
    min_ranked_genes = minimum_ranked_genes
  )

  result_key <- paste(mode, source_name, e_gene, sep = "__")
  if (nrow(rank_result$mapping) > 0) {
    rank_mappings[[result_key]] <- rank_result$mapping |>
      dplyr::mutate(Mode = mode, source = source_name, E_gene = e_gene, .before = 1)
  }

  if (is.null(rank_result$gene_list)) {
    failures[[length(failures) + 1L]] <- tibble::tibble(
      Mode = mode,
      source = source_name,
      E_gene = e_gene,
      analysis = "mapping/rank",
      message = paste0("Fewer than ", minimum_ranked_genes, " mapped genes or no beta variation")
    )
    next
  }

  gsea <- run_signed_beta_gsea(
    rank_result$gene_list,
    min_gs_size = minimum_gene_set_size,
    max_gs_size = maximum_gene_set_size,
    seed = seed
  )
  if (nrow(gsea$results) > 0) {
    enrichment_results[[result_key]] <- gsea$results |>
      dplyr::mutate(Mode = mode, source = source_name, E_gene = e_gene, .before = 1)
  }
  if (length(gsea$failures) > 0) {
    failures[[length(failures) + 1L]] <- tibble::tibble(
      Mode = mode,
      source = source_name,
      E_gene = e_gene,
      analysis = "GSEA",
      message = gsea$failures
    )
  }
}

all_ranks <- dplyr::bind_rows(rank_mappings)
all_enrichment <- dplyr::bind_rows(enrichment_results)
all_failures <- dplyr::bind_rows(failures)

readr::write_tsv(all_ranks, file.path(output_dir, "ranked_targets", "all_source_ranked_targets.tsv"))
readr::write_tsv(all_enrichment, file.path(output_dir, "enrichment_tables", "all_source_enrichment.tsv"))
readr::write_tsv(all_failures, file.path(output_dir, "gsea_failures.tsv"))

if (nrow(all_enrichment) == 0) {
  stop("No enrichment result was generated; inspect gsea_failures.tsv.", call. = FALSE)
}

# Delta-NES is defined only for terms present in both source-specific GSEA
# results. Missing source-term combinations are not imputed as NES = 0.
tcga <- all_enrichment |>
  dplyr::filter(.data$source == "TCGA") |>
  dplyr::select(
    .data$Mode, .data$E_gene, .data$Type, .data$ID, .data$Description,
    NES_TCGA = .data$NES,
    p_adjust_TCGA = .data$p.adjust
  )

gtex <- all_enrichment |>
  dplyr::filter(.data$source == "GTEx") |>
  dplyr::select(
    .data$Mode, .data$E_gene, .data$Type, .data$ID, .data$Description,
    NES_GTEx = .data$NES,
    p_adjust_GTEx = .data$p.adjust
  )

delta_nes <- dplyr::inner_join(
  tcga,
  gtex,
  by = c("Mode", "E_gene", "Type", "ID", "Description")
) |>
  dplyr::mutate(delta_NES = .data$NES_TCGA - .data$NES_GTEx) |>
  dplyr::arrange(factor(.data$Mode, levels = mode_order), .data$Type, .data$ID, .data$E_gene)

readr::write_tsv(
  delta_nes,
  file.path(output_dir, "enrichment_tables", "matched_TCGA_GTEx_delta_NES.tsv")
)

for (mode in mode_order) {
  for (type_name in c("GO-BP", "KEGG")) {
    selected <- delta_nes |>
      dplyr::filter(.data$Mode == mode, .data$Type == type_name)
    output_file <- file.path(
      output_dir,
      "heatmaps",
      paste0(safe_name(mode), "_", safe_name(type_name), "_delta_NES.pdf")
    )
    draw_nes_heatmap(
      selected,
      row_column = "Description",
      value_column = "delta_NES",
      column_column = "E_gene",
      title = paste(mode, type_name, "TCGA - GTEx delta NES"),
      output_file = output_file,
      top_n = top_terms_per_heatmap,
      significance_filter = function(data) {
        dplyr::filter(
          data,
          (!is.na(.data$p_adjust_TCGA) & .data$p_adjust_TCGA < plot_adjusted_p_cutoff) |
            (!is.na(.data$p_adjust_GTEx) & .data$p_adjust_GTEx < plot_adjusted_p_cutoff)
        )
      }
    )
  }
}

write_run_provenance(
  output_dir,
  beta_file,
  list(
    analysis = "tcga_gtex_preranked_gsea",
    beta_scope = "source_specific",
    sample_split = input_sample_split,
    sample_split_evidence = "input_declaration_only_not_independently_verified",
    target_gene_score = "signed_beta_of_maximum_absolute_beta_site",
    delta_nes = "NES_TCGA_minus_NES_GTEx_for_matched_terms",
    seed = seed,
    minimum_ranked_genes = minimum_ranked_genes,
    minimum_gene_set_size = minimum_gene_set_size,
    maximum_gene_set_size = maximum_gene_set_size,
    plot_adjusted_p_cutoff = plot_adjusted_p_cutoff,
    top_terms_per_heatmap = top_terms_per_heatmap
  )
)

message("Completed TCGA-GTEx GO-BP/KEGG GSEA: ", normalizePath(output_dir))
