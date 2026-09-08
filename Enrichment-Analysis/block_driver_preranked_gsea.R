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
if (length(args) != 3) {
  stop(
    "Usage: Rscript block_driver_preranked_gsea.R ",
    "<driver_groups.tsv> <ko_like_beta.tsv[.gz]> <output_dir>",
    call. = FALSE
  )
}

driver_file <- args[[1]]
beta_file <- args[[2]]
output_dir <- args[[3]]

seed <- 42L
minimum_ranked_genes <- 20L
minimum_gene_set_size <- 5L
maximum_gene_set_size <- 1000L
plot_adjusted_p_cutoff <- 0.05
top_terms_per_heatmap <- 25L

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(output_dir, "ranked_targets"), showWarnings = FALSE)
dir.create(file.path(output_dir, "enrichment_tables"), showWarnings = FALSE)
dir.create(file.path(output_dir, "heatmaps"), showWarnings = FALSE)

drivers <- readr::read_tsv(driver_file, show_col_types = FALSE)
assert_columns(drivers, c("source", "cluster", "gene_label"), "Driver table")
drivers <- drivers |>
  dplyr::transmute(
    source = clean_text(.data$source),
    cluster = clean_text(.data$cluster),
    E_gene = clean_text(.data$gene_label),
    group = safe_name(paste(.data$source, .data$cluster, sep = "_"))
  ) |>
  dplyr::filter(.data$source != "", .data$cluster != "", .data$E_gene != "") |>
  dplyr::distinct()

if (nrow(drivers) == 0) stop("Driver table contains no usable rows.", call. = FALSE)

raw_beta <- readr::read_tsv(beta_file, show_col_types = FALSE)
input_sample_split <- declared_sample_split(raw_beta)

if (all(c("gene_name", "target_gene", "beta") %in% colnames(raw_beta))) {
  if ("metric" %in% colnames(raw_beta)) {
    observed_metrics <- unique(tolower(clean_text(raw_beta$metric)))
    observed_metrics <- observed_metrics[observed_metrics != ""]
    if (!identical(observed_metrics, "ratio")) {
      stop("The block analysis requires editing-ratio beta values only.", call. = FALSE)
    }
  }

  if ("perturb_mode" %in% colnames(raw_beta)) {
    raw_beta <- raw_beta |>
      dplyr::filter(tolower(clean_text(.data$perturb_mode)) == "knockout")
    if (nrow(raw_beta) == 0) {
      stop("No knockout rows were found in the beta table.", call. = FALSE)
    }
  }

  if ("group_name" %in% colnames(raw_beta)) {
    observed_groups <- unique(toupper(clean_text(raw_beta$group_name)))
    observed_groups <- observed_groups[observed_groups != ""]
    if (!identical(observed_groups, "ALL")) {
      stop(
        "Use beta output generated with --group_mode all; module membership ",
        "is supplied by the driver table, not by sample-subset beta rows.",
        call. = FALSE
      )
    }
  }

  site_column <- if ("target_site" %in% colnames(raw_beta)) "target_site" else NULL
  beta_rows <- raw_beta |>
    dplyr::transmute(
      E_gene = clean_text(.data$gene_name),
      I_gene = clean_text(.data$target_gene),
      site = if (is.null(site_column)) NA_character_ else clean_text(.data[[site_column]]),
      beta = as.numeric(.data$beta)
    )
} else if (all(c("E name", "I name", "beta") %in% colnames(raw_beta))) {
  beta_rows <- raw_beta |>
    dplyr::transmute(
      E_gene = clean_text(.data[["E name"]]),
      I_gene = clean_text(.data[["I name"]]),
      site = NA_character_,
      beta = as.numeric(.data$beta)
    )
} else {
  stop(
    "Beta table must contain gene_name, target_gene, beta (BiCEI perturbation ",
    "output) or E name, I name, beta (legacy gene-level table).",
    call. = FALSE
  )
}

# A target gene can contain multiple retained editing sites. The signed mean
# preserves direction while preventing genes with many sites from appearing
# repeatedly in the preranked list.
gene_beta <- beta_rows |>
  dplyr::filter(.data$E_gene != "", .data$I_gene != "", is.finite(.data$beta)) |>
  dplyr::group_by(.data$E_gene, .data$I_gene) |>
  dplyr::summarise(
    beta = mean(.data$beta),
    n_sites = if (all(is.na(.data$site))) dplyr::n() else dplyr::n_distinct(.data$site),
    .groups = "drop"
  )

matched_driver_count <- dplyr::n_distinct(intersect(drivers$E_gene, gene_beta$E_gene))
if (matched_driver_count == 0) {
  stop("No driver expression genes matched the beta table.", call. = FALSE)
}

readr::write_tsv(
  drivers |>
    dplyr::group_by(.data$group, .data$source, .data$cluster) |>
    dplyr::summarise(n_driver_genes = dplyr::n_distinct(.data$E_gene), .groups = "drop"),
  file.path(output_dir, "driver_group_summary.tsv")
)

enrichment_results <- list()
rank_mappings <- list()
failures <- list()

for (e_gene in sort(intersect(unique(drivers$E_gene), unique(gene_beta$E_gene)))) {
  rank_result <- build_entrez_rank(
    gene_beta |>
      dplyr::filter(.data$E_gene == e_gene) |>
      dplyr::transmute(SYMBOL = .data$I_gene, beta = .data$beta, n_sites = .data$n_sites),
    min_ranked_genes = minimum_ranked_genes
  )

  if (nrow(rank_result$mapping) > 0) {
    rank_mappings[[e_gene]] <- rank_result$mapping |>
      dplyr::mutate(E_gene = e_gene, .before = 1)
  }

  if (is.null(rank_result$gene_list)) {
    failures[[length(failures) + 1L]] <- tibble::tibble(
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
    enrichment_results[[e_gene]] <- gsea$results |>
      dplyr::mutate(E_gene = e_gene, .before = 1)
  }
  if (length(gsea$failures) > 0) {
    failures[[length(failures) + 1L]] <- tibble::tibble(
      E_gene = e_gene,
      analysis = "GSEA",
      message = gsea$failures
    )
  }
}

all_ranks <- dplyr::bind_rows(rank_mappings)
all_enrichment <- dplyr::bind_rows(enrichment_results)
all_failures <- dplyr::bind_rows(failures)

readr::write_tsv(all_ranks, file.path(output_dir, "ranked_targets", "all_driver_ranked_targets.tsv"))
readr::write_tsv(all_failures, file.path(output_dir, "gsea_failures.tsv"))

if (nrow(all_enrichment) == 0) {
  stop("No enrichment result was generated; inspect gsea_failures.tsv.", call. = FALSE)
}

group_enrichment <- drivers |>
  dplyr::select(.data$group, .data$source, .data$cluster, .data$E_gene) |>
  dplyr::inner_join(all_enrichment, by = "E_gene")

readr::write_tsv(
  group_enrichment,
  file.path(output_dir, "enrichment_tables", "all_block_driver_enrichment.tsv")
)

for (group_name in sort(unique(group_enrichment$group))) {
  group_data <- group_enrichment |>
    dplyr::filter(.data$group == group_name)

  for (type_name in c("GO-BP", "KEGG")) {
    selected <- group_data |>
      dplyr::filter(.data$Type == type_name)
    output_file <- file.path(
      output_dir,
      "heatmaps",
      paste0(safe_name(group_name), "_", safe_name(type_name), "_NES.pdf")
    )
    draw_nes_heatmap(
      selected,
      row_column = "Description",
      value_column = "NES",
      column_column = "E_gene",
      title = paste(group_name, type_name, "NES"),
      output_file = output_file,
      top_n = top_terms_per_heatmap,
      significance_filter = function(data) {
        dplyr::filter(data, !is.na(.data$p.adjust), .data$p.adjust < plot_adjusted_p_cutoff)
      },
      palette = c("#B24A48", "#FFF7E6", "#2F6FAE")
    )
  }
}

write_run_provenance(
  output_dir,
  c(driver_file, beta_file),
  list(
    analysis = "block_driver_preranked_gsea",
    beta_scope = "global_KO_like",
    sample_split = input_sample_split,
    sample_split_evidence = "input_declaration_only_not_independently_verified",
    target_gene_collapse = "signed_mean_across_retained_editing_sites",
    seed = seed,
    minimum_ranked_genes = minimum_ranked_genes,
    minimum_gene_set_size = minimum_gene_set_size,
    maximum_gene_set_size = maximum_gene_set_size,
    plot_adjusted_p_cutoff = plot_adjusted_p_cutoff,
    top_terms_per_heatmap = top_terms_per_heatmap
  )
)

message("Completed block-driver GO-BP/KEGG GSEA: ", normalizePath(output_dir))
