#!/usr/bin/env Rscript

# Shared helpers for BiCEI signed-beta preranked enrichment analyses.

assert_columns <- function(data, required, label) {
  missing <- setdiff(required, colnames(data))
  if (length(missing) > 0) {
    stop(
      label, " is missing required columns: ",
      paste(missing, collapse = ", "),
      call. = FALSE
    )
  }
}

clean_text <- function(x) {
  stringr::str_squish(as.character(x))
}

safe_name <- function(x) {
  x |>
    stringr::str_replace_all("[^A-Za-z0-9_-]+", "_") |>
    stringr::str_replace_all("_+", "_") |>
    stringr::str_replace_all("^_|_$", "")
}

empty_enrichment <- function() {
  tibble::tibble(
    ID = character(),
    Description = character(),
    NES = double(),
    pvalue = double(),
    p.adjust = double(),
    setSize = integer(),
    core_enrichment = character(),
    Type = character()
  )
}

standardize_enrichment <- function(result, type) {
  if (is.null(result)) return(empty_enrichment())
  out <- as.data.frame(result)
  if (nrow(out) == 0) return(empty_enrichment())

  wanted <- c(
    "ID", "Description", "NES", "pvalue", "p.adjust",
    "setSize", "core_enrichment"
  )
  for (column in setdiff(wanted, colnames(out))) out[[column]] <- NA

  out |>
    dplyr::select(dplyr::all_of(wanted)) |>
    dplyr::mutate(
      Description = clean_text(.data$Description),
      NES = as.numeric(.data$NES),
      pvalue = as.numeric(.data$pvalue),
      p.adjust = as.numeric(.data$p.adjust),
      setSize = as.integer(.data$setSize),
      Type = type
    ) |>
    tibble::as_tibble()
}

build_entrez_rank <- function(target_table, min_ranked_genes = 20L) {
  assert_columns(target_table, c("SYMBOL", "beta"), "Target-gene table")

  ranked_symbols <- target_table |>
    dplyr::transmute(
      SYMBOL = clean_text(.data$SYMBOL),
      beta = as.numeric(.data$beta),
      n_sites = dplyr::coalesce(as.integer(.data$n_sites), 1L)
    ) |>
    dplyr::filter(.data$SYMBOL != "", is.finite(.data$beta)) |>
    dplyr::group_by(.data$SYMBOL) |>
    dplyr::summarise(
      beta = mean(.data$beta),
      n_sites = sum(.data$n_sites),
      .groups = "drop"
    )

  if (nrow(ranked_symbols) < min_ranked_genes) {
    return(list(gene_list = NULL, mapping = tibble::tibble()))
  }

  conversion <- tryCatch(
    suppressMessages(
      clusterProfiler::bitr(
        ranked_symbols$SYMBOL,
        fromType = "SYMBOL",
        toType = "ENTREZID",
        OrgDb = org.Hs.eg.db
      )
    ),
    error = function(error) NULL
  )
  if (is.null(conversion) || nrow(conversion) == 0) {
    return(list(gene_list = NULL, mapping = tibble::tibble()))
  }

  mapped <- ranked_symbols |>
    dplyr::inner_join(conversion, by = "SYMBOL") |>
    dplyr::filter(!is.na(.data$ENTREZID), is.finite(.data$beta)) |>
    dplyr::group_by(.data$ENTREZID) |>
    dplyr::slice_max(abs(.data$beta), n = 1, with_ties = FALSE) |>
    dplyr::ungroup() |>
    dplyr::arrange(dplyr::desc(.data$beta), .data$ENTREZID)

  if (nrow(mapped) < min_ranked_genes || dplyr::n_distinct(mapped$beta) < 2) {
    return(list(gene_list = NULL, mapping = mapped))
  }

  gene_list <- mapped$beta
  names(gene_list) <- mapped$ENTREZID
  gene_list <- sort(gene_list, decreasing = TRUE)
  list(gene_list = gene_list, mapping = mapped)
}

run_signed_beta_gsea <- function(
  gene_list,
  min_gs_size = 5L,
  max_gs_size = 1000L,
  seed = 42L
) {
  if (is.null(gene_list)) {
    return(list(results = empty_enrichment(), failures = character()))
  }

  set.seed(seed)
  failures <- character()

  go <- tryCatch(
    clusterProfiler::gseGO(
      geneList = gene_list,
      OrgDb = org.Hs.eg.db,
      ont = "BP",
      keyType = "ENTREZID",
      minGSSize = min_gs_size,
      maxGSSize = max_gs_size,
      pvalueCutoff = 1,
      pAdjustMethod = "BH",
      seed = TRUE,
      verbose = FALSE
    ),
    error = function(error) {
      failures <<- c(failures, paste0("GO-BP: ", conditionMessage(error)))
      NULL
    }
  )

  set.seed(seed)
  kegg <- tryCatch(
    clusterProfiler::gseKEGG(
      geneList = gene_list,
      organism = "hsa",
      keyType = "ncbi-geneid",
      minGSSize = min_gs_size,
      maxGSSize = max_gs_size,
      pvalueCutoff = 1,
      pAdjustMethod = "BH",
      seed = TRUE,
      verbose = FALSE
    ),
    error = function(error) {
      failures <<- c(failures, paste0("KEGG: ", conditionMessage(error)))
      NULL
    }
  )

  list(
    results = dplyr::bind_rows(
      standardize_enrichment(go, "GO-BP"),
      standardize_enrichment(kegg, "KEGG")
    ),
    failures = failures
  )
}

write_run_provenance <- function(output_dir, input_files, parameters) {
  input_files <- normalizePath(input_files, mustWork = TRUE)
  readr::write_tsv(
    tibble::tibble(
      input_file = input_files,
      md5 = unname(tools::md5sum(input_files))
    ),
    file.path(output_dir, "input_checksums.tsv")
  )

  parameter_lines <- paste(names(parameters), unlist(parameters), sep = "\t")
  writeLines(parameter_lines, file.path(output_dir, "run_parameters.tsv"))
  writeLines(capture.output(sessionInfo()), file.path(output_dir, "sessionInfo.txt"))
}

declared_sample_split <- function(data) {
  # Grouping labels (ALL, TCGA, GTEx) do not establish the selected sample split.
  if (!"sample_split" %in% colnames(data)) return("not_recorded_in_input")
  values <- tolower(trimws(as.character(data$sample_split)))
  if (anyNA(values) || any(values == "")) return("incompletely_recorded_in_input")
  values[values == "validation"] <- "val"
  if (length(unique(values)) != 1L) {
    stop("The input combines multiple declared sample splits.", call. = FALSE)
  }
  if (!values[[1]] %in% c("train", "val", "test", "all")) {
    stop("sample_split must be train, val, test, or all.", call. = FALSE)
  }
  values[[1]]
}

safe_heatmap_clustering <- function(matrix_data) {
  if (nrow(matrix_data) < 2L) {
    return(list(tree = FALSE, reason = "single_entry"))
  }
  distances <- stats::dist(matrix_data)
  if (any(!is.finite(distances))) {
    return(list(tree = FALSE, reason = "nonfinite_pairwise_distance_input_order_retained"))
  }
  list(tree = stats::hclust(distances, method = "ward.D2"), reason = "ward.D2")
}

draw_nes_heatmap <- function(
  data,
  row_column,
  value_column,
  column_column,
  title,
  output_file,
  top_n = 25L,
  significance_filter = NULL,
  palette = c("#2F6FAE", "#FFF7E6", "#B24A48")
) {
  assert_columns(data, c(row_column, value_column, column_column), "Heatmap table")
  if (length(top_n) != 1L || !is.finite(top_n) || top_n < 1L) {
    stop("top_n must be a positive integer.", call. = FALSE)
  }
  # Preserve the original per-cell significance filtering. Grey cells indicate
  # absent/filtered entries, not measured zero NES. Numerical GSEA tables retain
  # all computed results before this display-only filter.
  plot_data <- data |>
    dplyr::filter(is.finite(.data[[value_column]]))
  if (!is.null(significance_filter)) plot_data <- significance_filter(plot_data)
  if (nrow(plot_data) == 0) return(FALSE)

  top_rows <- plot_data |>
    dplyr::group_by(.data[[row_column]]) |>
    dplyr::summarise(
      score = max(abs(.data[[value_column]]), na.rm = TRUE),
      .groups = "drop"
    ) |>
    dplyr::arrange(dplyr::desc(.data$score), .data[[row_column]]) |>
    dplyr::slice_head(n = top_n) |>
    dplyr::pull(.data[[row_column]])

  wide <- plot_data |>
    dplyr::filter(.data[[row_column]] %in% top_rows) |>
    dplyr::group_by(.data[[row_column]], .data[[column_column]]) |>
    dplyr::summarise(
      value = .data[[value_column]][which.max(abs(.data[[value_column]]))],
      .groups = "drop"
    ) |>
    tidyr::pivot_wider(
      names_from = dplyr::all_of(column_column),
      values_from = "value"
    )

  matrix_data <- as.data.frame(wide)
  rownames(matrix_data) <- matrix_data[[row_column]]
  matrix_data[[row_column]] <- NULL
  matrix_data <- as.matrix(matrix_data)
  storage.mode(matrix_data) <- "numeric"
  if (nrow(matrix_data) == 0 || ncol(matrix_data) == 0) return(FALSE)

  row_cluster <- safe_heatmap_clustering(matrix_data)
  col_cluster <- safe_heatmap_clustering(t(matrix_data))
  row_order <- if (isFALSE(row_cluster$tree)) seq_len(nrow(matrix_data)) else row_cluster$tree$order
  col_order <- if (isFALSE(col_cluster$tree)) seq_len(ncol(matrix_data)) else col_cluster$tree$order
  ordered_matrix <- matrix_data[row_order, col_order, drop = FALSE]
  readr::write_tsv(
    tibble::as_tibble(ordered_matrix, rownames = "term"),
    paste0(output_file, ".matrix.tsv"),
    na = "NA"
  )
  readr::write_tsv(
    tibble::tibble(
      axis = c("row", "column"),
      clustering = c(row_cluster$reason, col_cluster$reason),
      missing_display = "grey95: absent or filtered; not zero NES"
    ),
    paste0(output_file, ".display.tsv")
  )

  scale_limit <- max(abs(matrix_data), na.rm = TRUE)
  if (!is.finite(scale_limit) || scale_limit == 0) scale_limit <- 1

  width <- max(7.5, ncol(matrix_data) * 0.23 + 4.5)
  height <- max(6, nrow(matrix_data) * 0.18 + 2.5)
  grDevices::pdf(output_file, width = width, height = height, useDingbats = FALSE)
  on.exit(grDevices::dev.off(), add = TRUE)
  pheatmap::pheatmap(
    matrix_data,
    scale = "none",
    color = grDevices::colorRampPalette(palette)(100),
    breaks = seq(-scale_limit, scale_limit, length.out = 101),
    cluster_rows = row_cluster$tree,
    cluster_cols = col_cluster$tree,
    labels_row = stringr::str_trunc(rownames(matrix_data), 70),
    clustering_method = "ward.D2",
    border_color = "grey85",
    na_col = "grey95",
    fontsize_row = 7,
    fontsize_col = 8,
    angle_col = 45,
    main = title
  )
  TRUE
}
