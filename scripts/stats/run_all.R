#!/usr/bin/env Rscript
# Fit every model, write summaries, figures, and LaTeX macros.
#
#   Rscript scripts/stats/run_all.R [ROOT] [N_PARALLEL]
#
# ROOT defaults to the working directory and must contain results/csv/.
# Outputs: results/stats/*.csv, results/stats/fits/*.rds (refit only when the
# data or the formula changed), results/figures/fig_stats_*.pdf,
# results/stats_macros.tex.

args <- commandArgs(trailingOnly = TRUE)
root <- normalizePath(if (length(args) >= 1) args[1] else ".")
n_par <- if (length(args) >= 2) as.integer(args[2]) else 6L

here <- local({
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f)) dirname(normalizePath(f)) else file.path(root, "scripts", "stats")
})
for (f in c("common.R", "prep.R", "models.R", "figures.R", "stats_macros.R")) source(file.path(here, f))

csv_dir <- file.path(root, "results", "csv")
stats_dir <- file.path(root, "results", "stats")
fit_dir <- file.path(stats_dir, "fits")
fig_dir <- file.path(root, "results", "figures")
dir.create(stats_dir, recursive = TRUE, showWarnings = FALSE)

atoms <- atom_lookup(csv_dir)
data <- list(
  band = prep_band(csv_dir, atoms),
  small = prep_small_neb(csv_dir, atoms),
  rgmin = prep_rgmin(csv_dir),
  tangent = prep_tangent(csv_dir),
  gpridge = prep_gpridge(csv_dir),
  rotation = prep_rotation(csv_dir)
)

# Run counts behind every model, including success under the barrier check.
focal_of <- c(band = "chart", small = "chart", rgmin = "solver", tangent = "variant", gpridge = "arm",
              rotation = "method")
strata_of <- list(band = c("scheme", "mlip"), small = "source", rgmin = character(), tangent = character(),
                  gpridge = character(), rotation = character())
ds <- list()
for (nm in names(data)) {
  d <- data[[nm]]
  if (is.null(d)) next
  st <- strata_of[[nm]][strata_of[[nm]] %in% names(d)]
  key <- if (length(st)) do.call(paste, c(lapply(st, function(s) as.character(d[[s]])), sep = " | ")) else "all"
  ds[[nm]] <- tibble(dataset = nm, level = as.character(d[[focal_of[[nm]]]]), stratum = key,
                     success = d$success, converged = as.integer(d$converged)) |>
    group_by(dataset, level, stratum) |>
    summarise(n_runs = n(), n_converged = sum(converged), n_success = sum(success), .groups = "drop")
  if (length(st)) {
    ds[[paste0(nm, "_all")]] <- ds[[nm]] |> group_by(dataset, level) |>
      summarise(n_runs = sum(n_runs), n_converged = sum(n_converged), n_success = sum(n_success),
                .groups = "drop") |> mutate(stratum = "all")
  }
}
write_csv(bind_rows(ds), file.path(stats_dir, "data_summary.csv"))
write_csv(kabsch_counts(csv_dir), file.path(stats_dir, "kabsch_counts.csv"))
saveRDS(data, file.path(stats_dir, "prepared_data.rds"))

run <- run_models(data, stats_dir, fit_dir, n_parallel = n_par)
make_figures(data, run$specs, fit_dir, fig_dir)

ex <- existing_macros(file.path(root, "results", c("macros.tex", "derived_macros.tex")))
nm <- write_stats_macros(stats_dir, file.path(root, "results", "stats_macros.tex"), existing = ex)
write_stats_tables(stats_dir)
message("wrote ", length(nm), " macros")
writeLines(capture.output(sessionInfo()), file.path(stats_dir, "sessionInfo.txt"))
