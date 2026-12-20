# Write results/stats_macros.tex from the summary CSVs under results/stats/.
#
# Macro names: <Prefix><Level><Stratum><Outcome><Field>, e.g.
#   \MlipSoapCiCallsPct   median % change in force calls, SOAP vs Cartesian, CI-NEB, averaged over MLIPs
#   \MlipSoapCiCallsLo / Hi    95% CrI of that % change
#   \MlipSoapCiCallsFold       median reduction factor (Cartesian / SOAP)
#   \MlipSoapCiSuccOr          median odds ratio of success
#   \GprMaternCallsPct, \GprCallsSigmaTask, ...
# A scheme against the reference scheme within one chart puts the chart first
# and names the reference, <Prefix><Chart><Scheme><Mlip>Vs<Reference><Outcome><Field>:
#   \MlipSoapMetricOciCallsRatio       force calls, SOAP metric OCI-NEB over Cartesian OCI-NEB
#   \MlipSoapMetricOciVsCiCallsRatio   force calls, SOAP metric OCI-NEB over SOAP CI-NEB
# A clash with results/macros.tex or results/derived_macros.tex stops the run.

model_prefix <- c(
  band_calls_chartx = "Mlip", band_calls_main = "MlipMain", band_calls_full = "MlipFull",
  band_succ_full = "Mlip", band_succ_main = "MlipMain", band_calls_chartx_scheme = "Mlip",
  small_calls = "NebSmall", small_succ = "NebSmall",
  rgmin_calls_main = "Rgmin", rgmin_calls_full = "RgminFull", rgmin_succ = "Rgmin",
  tangent_calls = "Tabl", tangent_succ = "Tabl",
  gpr_calls = "Gpr", gpr_calls_size = "GprSize", gpr_wall_main = "GprMain", gpr_wall_size = "Gpr", gpr_succ = "Gpr",
  rot_calls = "Rot", rot_succ = "Rot"
)

# Models whose rows contrast schemes within a chart (models.R, cross_draws).
cross_models <- c("band_calls_chartx_scheme")

level_token <- c(
  "SOAP" = "Soap", "ACE" = "Ace", "Morse-pair" = "Morse", "Cartesian" = "Cart",
  "SOAP (mean)" = "SoapMean", "Inverse distance" = "InvDist",
  "Euclidean L-BFGS" = "Eucl", "Lindh-precon. L-BFGS" = "Lindh", "Rigid-quotient RLBFGS" = "Rigid",
  "SOAP-precon. L-BFGS" = "SoapPrecon", "Morse-precon. L-BFGS" = "MorsePrecon",
  "Riemannian SOAP L-BFGS" = "SoapManifold", "Riemannian Morse L-BFGS" = "MorseManifold",
  "Improved + EW-high" = "Improved", "Improved + DNEB" = "Dneb", "Improved + EW-low" = "EwLow",
  "Improved + uniform" = "Uniform", "Bisector + EW-high" = "Bisector", "Spline + EW-high" = "Spline",
  "Pairwise" = "Pair", "SOAP residual (SE)" = "Se", "SOAP residual (Matern-5/2)" = "Matern",
  "CI-NEB" = "Ci", "OCI-NEB" = "Oci", "Metric OCI-NEB" = "MetricOci",
  "UMA-S-1.1" = "Uma", "PET-MAD" = "Pet",
  "GFN2-xTB" = "Xtb", "Model surfaces" = "Model", "all" = ""
)

camel <- function(x) {
  x <- as.character(x)
  out <- unname(level_token[x])
  miss <- is.na(out)
  if (any(miss)) {
    y <- gsub("[^A-Za-z ]", " ", x[miss])
    out[miss] <- vapply(strsplit(y, " +"), function(w) {
      w <- w[nzchar(w)]
      paste0(toupper(substring(w, 1, 1)), tolower(substring(w, 2)), collapse = "")
    }, "")
  }
  out
}

stratum_token <- function(s) {
  vapply(strsplit(as.character(s), " | ", fixed = TRUE), function(p) paste(camel(p), collapse = ""), "")
}

fmt_pct <- function(x) ifelse(abs(x) >= 10, sprintf("%.0f", x), sprintf("%.1f", x))
fmt_ratio <- function(x) ifelse(x >= 10, sprintf("%.0f", x), sprintf("%.2f", x))
fmt_p <- function(x) sprintf("%.2f", x)

outcome_token <- c(calls = "Calls", success = "Succ", wall = "Wall")

write_stats_macros <- function(stats_dir, out_path, existing = character()) {
  m <- list()
  put <- function(name, value) m[[name]] <<- value

  eff <- readr::read_csv(file.path(stats_dir, "effects.csv"), show_col_types = FALSE)
  # A stratum whose contrast equals the pooled one (main-effects models) adds
  # nothing, so only strata where the contrast varies get their own macros.
  pooled <- eff |> dplyr::filter(stratum == "all") |> dplyr::select(model, level, all_median = median)
  eff <- eff |> dplyr::left_join(pooled, by = c("model", "level")) |>
    dplyr::filter(stratum == "all" | is.na(all_median) | abs(log(median / all_median)) > 1e-9)
  # The same for a scheme contrast: its pooled row carries the chart alone.
  eff <- eff |> dplyr::mutate(is_x = model %in% cross_models,
                              x_chart = ifelse(is_x, sub(" \\| .*$", "", stratum), NA_character_),
                              x_sub = is_x & grepl(" | ", stratum, fixed = TRUE))
  x_pooled <- eff |> dplyr::filter(is_x, !x_sub) |> dplyr::select(model, level, x_chart, x_median = median)
  eff <- eff |> dplyr::left_join(x_pooled, by = c("model", "level", "x_chart")) |>
    dplyr::filter(!x_sub | is.na(x_median) | abs(log(median / x_median)) > 1e-9)
  for (i in seq_len(nrow(eff))) {
    r <- eff[i, ]
    pre <- model_prefix[[r$model]] %||% camel(r$model)
    base <- if (r$model %in% cross_models) {
      # The stratum is the chart, then the potential when the row is not pooled over it.
      part <- strsplit(as.character(r$stratum), " | ", fixed = TRUE)[[1]]
      paste0(pre, camel(part[1]), camel(r$level), paste(camel(part[-1]), collapse = ""),
             "Vs", camel(r$reference), outcome_token[[r$outcome]])
    } else {
      paste0(pre, camel(r$level), stratum_token(r$stratum), outcome_token[[r$outcome]])
    }
    if (r$outcome == "success") {
      put(paste0(base, "Or"), fmt_ratio(r$median))
      put(paste0(base, "OrLo"), fmt_ratio(r$lo))
      put(paste0(base, "OrHi"), fmt_ratio(r$hi))
    } else {
      put(paste0(base, "Pct"), fmt_pct(r$pct))
      put(paste0(base, "Lo"), fmt_pct(r$pct_lo))
      put(paste0(base, "Hi"), fmt_pct(r$pct_hi))
      put(paste0(base, "Fold"), fmt_ratio(r$fold))
      put(paste0(base, "FoldLo"), fmt_ratio(r$fold_lo))
      put(paste0(base, "FoldHi"), fmt_ratio(r$fold_hi))
      put(paste0(base, "Ratio"), fmt_ratio(r$median))
      put(paste0(base, "RatioLo"), fmt_ratio(r$lo))
      put(paste0(base, "RatioHi"), fmt_ratio(r$hi))
    }
    put(paste0(base, "Pbelow"), fmt_p(r$p_below_1))
  }

  pr_path <- file.path(stats_dir, "success_prob.csv")
  if (file.exists(pr_path) && length(readLines(pr_path, n = 2)) > 1) {
    pr <- readr::read_csv(pr_path, show_col_types = FALSE)
    for (i in seq_len(nrow(pr))) {
      r <- pr[i, ]
      base <- paste0(model_prefix[[r$model]] %||% camel(r$model), camel(r$level), stratum_token(r$stratum), "SuccProb")
      put(base, fmt_p(r$median)); put(paste0(base, "Lo"), fmt_p(r$lo)); put(paste0(base, "Hi"), fmt_p(r$hi))
    }
  }

  dg <- readr::read_csv(file.path(stats_dir, "diagnostics.csv"), show_col_types = FALSE)
  models <- readr::read_csv(file.path(stats_dir, "models.csv"), show_col_types = FALSE)
  sd_rows <- dg[grepl("^sd_(task|system)__Intercept$", dg$variable), ]
  for (i in seq_len(nrow(sd_rows))) {
    r <- sd_rows[i, ]
    oc <- models$outcome[models$model == r$model]
    base <- paste0(model_prefix[[r$model]] %||% camel(r$model), outcome_token[[oc]], "SigmaTask")
    put(base, sprintf("%.2f", r$median)); put(paste0(base, "Lo"), sprintf("%.2f", r$q2.5))
    put(paste0(base, "Hi"), sprintf("%.2f", r$q97.5))
  }
  # Size interactions (log n_atoms slopes of the log ratio), e.g. \GprSeWallSizeSlope.
  eff_levels <- unique(eff$level)
  # brms coefficient names mangle '-' to M, '/' to D, '+' to P and drop spaces and brackets.
  key <- function(x) gsub("[ ()]", "", gsub("-", "M", gsub("/", "D", gsub("+", "P", x, fixed = TRUE))))
  sl <- dg[grepl("^b_[A-Za-z]+.*:log_n_c$", dg$variable) & dg$model %in% names(model_prefix), ]
  for (i in seq_len(nrow(sl))) {
    r <- sl[i, ]
    term <- sub("^b_(.*):log_n_c$", "\\1", r$variable)
    lvl <- eff_levels[vapply(eff_levels, function(l) endsWith(term, key(l)), TRUE)]
    if (length(lvl) != 1) next
    oc <- models$outcome[models$model == r$model]
    base <- paste0(model_prefix[[r$model]], camel(lvl), outcome_token[[oc]], "SizeSlope")
    put(base, sprintf("%.2f", r$median)); put(paste0(base, "Lo"), sprintf("%.2f", r$q2.5))
    put(paste0(base, "Hi"), sprintf("%.2f", r$q97.5))
  }
  put("StatsNumModels", as.character(nrow(models)))
  put("StatsMaxRhat", sprintf("%.3f", max(dg$rhat, na.rm = TRUE)))
  put("StatsMinEssBulk", sprintf("%.0f", min(dg$ess_bulk, na.rm = TRUE)))
  put("StatsMinEssTail", sprintf("%.0f", min(dg$ess_tail, na.rm = TRUE)))
  div <- dg |> dplyr::distinct(model, divergences)
  put("StatsDivergences", as.character(sum(div$divergences)))
  put("StatsChains", as.character(STATS_CHAINS))
  put("StatsIter", as.character(STATS_ITER))
  put("StatsWarmup", as.character(STATS_WARMUP))
  put("StatsDraws", as.character(STATS_CHAINS * (STATS_ITER - STATS_WARMUP)))
  put("StatsSeed", as.character(STATS_SEED))
  put("StatsAdaptDelta", sprintf("%.2f", STATS_ADAPT_DELTA))
  put("StatsBarrierTolMeV", sprintf("%.0f", 1000 * BARRIER_TOL_EV))
  kb_path <- file.path(stats_dir, "kabsch_counts.csv")
  if (file.exists(kb_path) && length(readLines(kb_path, n = 2)) > 1) {
    kb <- readr::read_csv(kb_path, show_col_types = FALSE)
    put("StatsKabschRuns", as.character(sum(kb$n)))
    put("StatsKabschConverged", as.character(sum(kb$converged)))
  }

  lo <- readr::read_csv(file.path(stats_dir, "loo.csv"), show_col_types = FALSE)
  for (i in seq_len(nrow(lo))) {
    r <- lo[i, ]
    base <- paste0("Loo", camel(gsub("_", " ", r$model)))
    put(paste0(base, "Diff"), sprintf("%.1f", r$elpd_diff))
    put(paste0(base, "Se"), sprintf("%.1f", r$se_diff))
    put(paste0(base, "HighK"), as.character(r$n_pareto_k_gt_0.7))
  }

  sc_path <- file.path(stats_dir, "shape_cv.csv")
  if (file.exists(sc_path) && length(readLines(sc_path, n = 2)) > 1) {
    sc <- readr::read_csv(sc_path, show_col_types = FALSE)
    for (i in seq_len(nrow(sc))) {
      r <- sc[i, ]
      base <- paste0(model_prefix[[r$model]] %||% camel(r$model), camel(r$level), "AngleCv")
      put(base, sprintf("%.2f", r$cv_median)); put(paste0(base, "Lo"), sprintf("%.2f", r$cv_lo))
      put(paste0(base, "Hi"), sprintf("%.2f", r$cv_hi))
      put(paste0(base, "CartRatio"), fmt_ratio(r$cv_ratio_to_ref))
      put(paste0(base, "CartRatioLo"), fmt_ratio(r$cv_ratio_lo))
      put(paste0(base, "CartRatioHi"), fmt_ratio(r$cv_ratio_hi))
    }
  }

  ds_path <- file.path(stats_dir, "data_summary.csv")
  if (file.exists(ds_path)) {
    ds <- readr::read_csv(ds_path, show_col_types = FALSE)
    for (i in seq_len(nrow(ds))) {
      r <- ds[i, ]
      base <- paste0(camel(gsub("_", " ", r$dataset)), "Data", camel(r$level), stratum_token(r$stratum))
      put(paste0(base, "Succ"), as.character(r$n_success)); put(paste0(base, "Runs"), as.character(r$n_runs))
    }
  }

  nm <- names(m)
  bad <- nm[!grepl("^[A-Za-z]+$", nm)]
  if (length(bad)) stop("non-letter macro names: ", paste(bad, collapse = ", "))
  clash <- intersect(nm, existing)
  if (length(clash)) stop("macro names clash with existing macros: ", paste(clash, collapse = ", "))
  dup <- nm[duplicated(nm)]
  if (length(dup)) stop("duplicate macro names: ", paste(dup, collapse = ", "))
  lines <- c("% Auto-generated by scripts/stats/run_all.R -- do not edit manually",
             sprintf("\\newcommand{\\%s}{%s}", nm, unlist(m)))
  writeLines(lines, out_path)
  invisible(nm)
}

existing_macros <- function(paths) {
  out <- character()
  for (p in paths) {
    if (!file.exists(p)) next
    x <- readLines(p, warn = FALSE)
    out <- c(out, sub("^\\\\(re)?newcommand\\{\\\\([A-Za-z]+)\\}.*$", "\\2",
                      grep("^\\\\(re)?newcommand\\{\\\\[A-Za-z]+\\}", x, value = TRUE)))
  }
  unique(out)
}

# LaTeX tabular bodies for the SI: one row per model (convergence) and one
# row per candidate structure (LOO). Included with \input in the SI tables.
tex_escape <- function(x) gsub("~", "\\\\textasciitilde{}", gsub("([_&%#$])", "\\\\\\1", x), fixed = FALSE)

write_stats_tables <- function(stats_dir) {
  dg <- readr::read_csv(file.path(stats_dir, "diagnostics.csv"), show_col_types = FALSE)
  models <- readr::read_csv(file.path(stats_dir, "models.csv"), show_col_types = FALSE)
  per <- dg |> dplyr::group_by(model) |>
    dplyr::summarise(rhat = max(rhat, na.rm = TRUE), bulk = min(ess_bulk, na.rm = TRUE),
                     tail = min(ess_tail, na.rm = TRUE), div = max(divergences), .groups = "drop") |>
    dplyr::right_join(models, by = "model")
  per <- per[match(models$model, per$model), ]
  fam <- c(negbinomial = "NB", bernoulli = "Bern.", lognormal = "LogN")
  rows <- sprintf("\\texttt{%s} & %s & \\texttt{%s} & %d & %.3f & %.0f & %.0f & %d \\\\",
                  tex_escape(per$model), fam[per$family], tex_escape(gsub(" +", " ", per$formula)),
                  as.integer(per$n_obs), per$rhat, per$bulk, per$tail, as.integer(per$div))
  writeLines(rows, file.path(stats_dir, "diagnostics_table.tex"))

  lo <- readr::read_csv(file.path(stats_dir, "loo.csv"), show_col_types = FALSE)
  lo <- lo[lo$group %in% lo$group[duplicated(lo$group)], ]
  rows <- sprintf("%s & \\texttt{%s} & %.1f & %.1f & %.1f & %d \\\\",
                  tex_escape(lo$group), tex_escape(lo$model), lo$elpd_diff, lo$se_diff, lo$elpd_loo,
                  as.integer(lo$n_pareto_k_gt_0.7))
  writeLines(rows, file.path(stats_dir, "loo_table.tex"))
}
