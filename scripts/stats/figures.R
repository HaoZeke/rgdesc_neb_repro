# Figures from the fitted models: posterior multiplicative effects, success
# probabilities with odds-ratio insets, and per-task ratios ordered by size.

read_draws <- function(fit_dir, name) {
  p <- file.path(fit_dir, paste0(name, "_draws.rds"))
  if (file.exists(p)) readRDS(p) else NULL
}

read_fit <- function(fit_dir, name) {
  p <- file.path(fit_dir, paste0(name, ".rds"))
  if (file.exists(p)) readRDS(p) else NULL
}

split_stratum <- function(d, names) {
  if (!length(names)) return(d)
  parts <- strsplit(d$stratum, " | ", fixed = TRUE)
  for (i in seq_along(names)) d[[names[i]]] <- vapply(parts, function(p) if (length(p) >= i) p[i] else "all", "")
  d
}

# A colour belongs to a label. Labels outside PAL_CHART take theirs from the
# full level set of their dataset, registered once, so a panel that omits the
# reference level draws the remaining labels in the colours they have elsewhere.
LEVEL_COLOURS <- new.env()

register_level_colours <- function(data) {
  focal <- c(band = "chart", small = "chart", rgmin = "solver", tangent = "variant", rotation = "method")
  for (nm in intersect(names(focal), names(data))) {
    d <- data[[nm]]
    if (is.null(d)) next
    lv <- levels(d[[focal[[nm]]]])
    lv <- lv[!(lv %in% names(PAL_CHART))]
    for (i in seq_along(lv)) assign(lv[i], PAL_GROUP[(i - 1) %% length(PAL_GROUP) + 1], envir = LEVEL_COLOURS)
  }
}

level_colours <- function(levels) {
  cols <- vapply(levels, function(l) {
    if (l %in% names(PAL_CHART)) return(unname(PAL_CHART[l]))
    if (!exists(l, envir = LEVEL_COLOURS, inherits = FALSE)) stop("no colour registered for level ", l)
    get(l, envir = LEVEL_COLOURS)
  }, "")
  names(cols) <- levels
  cols
}

# Posterior of the multiplicative change against the reference level.
ratio_panel <- function(cd, fill_by = NULL, facet_by = NULL, xlab = "Multiplicative change in force calls",
                        ref_label = NULL, fill_values = NULL, single_fill = NULL) {
  cd$ratio <- exp(cd$log_ratio)
  lv <- unique(cd$level)
  cd$level <- factor(cd$level, levels = rev(lv))
  aes_fill <- if (is.null(fill_by)) aes(fill = level) else aes(fill = .data[[fill_by]])
  if (!is.null(single_fill)) fill_values <- setNames(rep(single_fill, length(lv)), lv)
  p <- ggplot(cd, aes(x = ratio, y = level)) + aes_fill +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey35", linewidth = 0.35) +
    stat_halfeye(.width = c(0.66, 0.95), point_interval = "median_qi", slab_alpha = 0.65,
                 position = position_dodge(width = if (is.null(fill_by)) 0 else 0.65),
                 height = if (is.null(fill_by)) 0.9 else 0.55,
                 point_size = 1.1, interval_size_range = c(0.5, 1.4), normalize = "groups") +
    scale_x_log10(breaks = c(0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20), labels = function(x) format(x, drop0trailing = TRUE)) +
    labs(x = xlab, y = NULL) + theme_stats()
  if (is.null(fill_by)) {
    p <- p + scale_fill_manual(values = if (is.null(single_fill)) level_colours(lv) else fill_values,
                               guide = "none")
  } else if (!is.null(fill_values)) {
    p <- p + scale_fill_manual(values = fill_values, name = NULL)
  } else {
    p <- p + scale_fill_manual(values = PAL_GROUP, name = NULL)
  }
  if (!is.null(facet_by)) p <- p + facet_wrap(vars(.data[[facet_by]]), nrow = 1)
  if (!is.null(ref_label)) p <- p + labs(subtitle = paste("Reference:", ref_label)) +
    theme(plot.subtitle = element_text(size = rel(0.9), colour = "grey25"))
  p
}

# Population-averaged (marginal) success probability integrating over task
# random intercepts, with the odds-ratio posterior as an inset.
success_panel <- function(pd, cd, facet_by = NULL, inset = TRUE, order = NULL, tag = NULL) {
  lv <- if (is.null(order)) unique(as.character(pd$level)) else intersect(order, unique(as.character(pd$level)))
  pd$level <- factor(pd$level, levels = rev(lv))
  # Empty space below the slabs holds the odds-ratio inset, so it covers no data.
  pad <- if (inset && !is.null(cd)) 0.7 * (length(lv) - 0.4) else 0.6
  p <- ggplot(pd, aes(x = p, y = level, fill = level)) +
    stat_halfeye(.width = c(0.66, 0.95), point_interval = "median_qi", slab_alpha = 0.65,
                 point_size = 1.1, interval_size_range = c(0.5, 1.4), normalize = "groups", height = 0.9) +
    scale_fill_manual(values = level_colours(lv), guide = "none") +
    scale_y_discrete(expand = expansion(add = c(pad, 0.9))) +
    scale_x_continuous(limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1)) +
    labs(x = "Marginal success probability", y = NULL) + theme_stats()
  if (!is.null(facet_by)) p <- p + facet_wrap(vars(.data[[facet_by]]), nrow = 1)
  if (!is.null(tag)) p <- p + labs(tag = tag)
  if (!inset || is.null(cd)) return(p)
  cd$or <- exp(cd$log_ratio)
  lv2 <- intersect(lv, unique(as.character(cd$level)))
  cd$level <- factor(cd$level, levels = rev(lv2))
  col_by <- if (!is.null(facet_by) && facet_by %in% names(cd)) facet_by else NULL
  ins <- ggplot(cd, aes(x = or, y = level)) +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey35", linewidth = 0.3) +
    stat_pointinterval(aes(colour = if (is.null(col_by)) level else .data[[col_by]]),
                       .width = c(0.66, 0.95), point_interval = "median_qi", point_size = 0.8,
                       interval_size_range = c(0.4, 1.1),
                       position = position_dodge(width = if (is.null(col_by)) 0 else 0.6)) +
    scale_x_log10(labels = function(x) format(x, drop0trailing = TRUE)) +
    labs(x = "Odds ratio vs reference", y = NULL, colour = NULL) + theme_stats(base_size = 5.5) +
    theme(plot.background = element_rect(fill = "white", colour = "grey60", linewidth = 0.3),
          legend.position = if (is.null(col_by)) "none" else "right",
          legend.key.size = unit(0.2, "cm"), legend.margin = margin(0, 0, 0, 0))
  ins <- if (is.null(col_by)) ins + scale_colour_manual(values = level_colours(lv2)) else
    ins + scale_colour_manual(values = c("CI-NEB" = "#4E5D6C", "OCI-NEB" = "#D81B60", "Metric OCI-NEB" = "#E69F00"))
  top <- 0.9 * pad / (length(lv) - 1 + pad + 0.9)
  right <- if (is.null(facet_by)) 0.62 else 0.5
  p + inset_element(ins, left = 0.01, bottom = 0.01, right = right, top = top, align_to = "panel",
                    ignore_tag = TRUE)
}

# Exploratory per-task ratios against the reference level, with the model
# estimate as a band. Tasks are ordered by n_atoms (then reference barrier).
task_label <- function(task) {
  s <- as.character(task)
  mlip <- ifelse(grepl("^uma[_:]", s), "UMA", ifelse(grepl("^metatomic[_:]", s), "PET",
                 ifelse(grepl("^xtb[_:]", s), "xTB", "")))
  base <- sub("^(uma|metatomic|xtb)[_:]", "", s)
  base <- sub("^[0-9]+_", "", base)
  base <- gsub("[_:]", " ", base)
  base <- sub(" rot([0-9]+)", " \\1\u00b0", base)
  pretty <- c("^hcn h2" = "HCN + H2", "^hcnh2" = "HCNH2", "^hcn" = "HCN", "^h2co" = "H2CO",
              "^hnccs" = "HNCCS", "^hocl" = "HOCl", "^hcch" = "HCCH", "^ch3o" = "CH3O",
              "^h2cnh" = "H2CNH", "^h2po4 anion" = "H2PO4-", "^hconh3 cation" = "HCONH3+",
              "^hconhoh" = "HCONHOH", "^hf abstraction" = "HF abstraction",
              "^ethane h2 abstraction" = "Ethane H2 abstr.", "^vinyl alcohol" = "Vinyl alcohol",
              "^claisen" = "Claisen", "^parentdielsalder" = "Diels-Alder", "^lj7 clean" = "LJ7",
              "^lj7" = "LJ7", "^cu100 hop" = "Cu(100) hop", "^tetrazine" = "Tetrazine",
              "^silylene insertion" = "Silylene insertion", "^acrolein rot" = "Acrolein rot.",
              "^cyclopropyl" = "Cyclopropyl", "^bicyclobutane" = "Bicyclobutane",
              "^trans butadiene" = "trans-Butadiene", "^formyloxyethyl" = "Formyloxyethyl")
  for (pat in names(pretty)) {
    hit <- grepl(pat, base)
    base[hit] <- sub(pat, pretty[[pat]], base[hit])
  }
  base <- sub(" (arc|linear|idpp)$", ", \\1", base)
  ifelse(nzchar(mlip), paste0(base, " (", mlip, ")"), base)
}

pair_ratios <- function(d, focal, keys = character()) {
  ref <- levels(d[[focal]])[1]
  r0 <- d |> filter(.data[[focal]] == ref) |>
    group_by(across(all_of(c("task", keys)))) |>
    summarise(ref_calls = min(calls), ref_ok = max(success), .groups = "drop")
  d |> filter(.data[[focal]] != ref) |>
    inner_join(r0, by = c("task", keys)) |>
    mutate(ratio = calls / ref_calls,
           status = case_when(success == 1 & ref_ok == 1 ~ "both succeed",
                              success == 1 & ref_ok == 0 ~ "reference failed",
                              success == 0 & ref_ok == 1 ~ "this method failed",
                              TRUE ~ "both failed"),
           level = .data[[focal]])
}

task_order <- function(d) {
  o <- d |> group_by(task) |>
    summarise(n = suppressWarnings(max(n_atoms, na.rm = TRUE)),
              b = suppressWarnings(stats::median(ref_barrier, na.rm = TRUE)), .groups = "drop") |>
    mutate(n = ifelse(is.finite(n), n, NA_real_)) |>
    arrange(n, b, as.character(task))
  lab <- ifelse(is.na(o$n), task_label(o$task), paste0(task_label(o$task), " [", o$n, "]"))
  setNames(lab, as.character(o$task))
}

pairs_panel <- function(pr, labels, band = NULL, facet_by = NULL, ylab = "Force calls relative to reference") {
  pr$task_lab <- factor(labels[as.character(pr$task)], levels = unname(labels))
  lv <- union(levels(droplevels(factor(pr$level))), if (!is.null(band)) unique(as.character(band$level)))
  shapes <- c("both succeed" = 16, "reference failed" = 17, "this method failed" = 4, "both failed" = 1)
  p <- ggplot(pr, aes(x = task_lab, y = ratio, colour = level))
  if (!is.null(band)) {
    p <- p + geom_rect(data = band, inherit.aes = FALSE,
                       aes(xmin = -Inf, xmax = Inf, ymin = lo, ymax = hi, fill = level), alpha = 0.08) +
      geom_hline(data = band, aes(yintercept = median, colour = level), linewidth = 0.4, linetype = "solid") +
      scale_fill_manual(values = level_colours(lv), guide = "none")
  }
  p <- p + geom_hline(yintercept = 1, linetype = "dashed", colour = "grey35", linewidth = 0.35) +
    geom_point(aes(shape = status), size = 1.4, stroke = 0.6,
               position = position_dodge(width = 0.6)) +
    scale_shape_manual(values = shapes, name = NULL, drop = TRUE) +
    scale_colour_manual(values = level_colours(lv), name = NULL) +
    scale_y_log10(labels = function(x) format(x, drop0trailing = TRUE)) +
    labs(x = NULL, y = ylab) + theme_stats() +
    theme(axis.text.x = element_text(angle = 40, hjust = 1, size = rel(0.85)), legend.position = "bottom",
          legend.box = "vertical", legend.spacing.y = unit(0, "cm"), legend.margin = margin(0, 0, 0, 0))
  if (!is.null(facet_by)) p <- p + facet_wrap(vars(.data[[facet_by]]), ncol = 1)
  p
}

band_from_draws <- function(cd, group_vars = character()) {
  cd |> group_by(across(all_of(c(".draw", "level", group_vars)))) |>
    summarise(log_ratio = mean(log_ratio), .groups = "drop") |>
    group_by(across(all_of(c("level", group_vars)))) |>
    summarise(median = exp(median(log_ratio)), lo = exp(quantile(log_ratio, 0.025)),
              hi = exp(quantile(log_ratio, 0.975)), .groups = "drop")
}

# ------------------------------------------------------------------ figures

fig_bands <- function(data, fit_dir, fig_dir) {
  b <- data$band
  dc <- read_draws(fit_dir, "band_calls_chartx")
  if (is.null(b) || is.null(dc)) return(invisible(NULL))
  # Facets follow the order of the schemes in the data, not the alphabet.
  in_order <- function(d) { d$scheme <- factor(d$scheme, levels = levels(b$scheme)); d }
  cd <- dc$contrast_draws |> filter(grepl(" | ", stratum, fixed = TRUE)) |> split_stratum(c("scheme", "mlip")) |>
    in_order()
  pa <- ratio_panel(cd, fill_by = "mlip", facet_by = "scheme",
                    fill_values = c("UMA-S-1.1" = "#D81B60", "PET-MAD" = "#1E88E5"),
                    xlab = "Force calls relative to Cartesian (ratio)") +
    theme(legend.position = "top", legend.direction = "horizontal")
  ds <- read_draws(fit_dir, "band_succ_full")
  pb <- NULL
  if (!is.null(ds)) {
    pd <- ds$prob_draws |> split_stratum(c("scheme", "mlip")) |>
      group_by(.draw, level, scheme) |> summarise(p = mean(p), .groups = "drop") |> in_order()
    sc <- ds$contrast_draws |> filter(grepl(" | ", stratum, fixed = TRUE)) |> split_stratum(c("scheme", "mlip")) |>
      filter(mlip == levels(b$mlip)[1]) |> in_order()
    pb <- success_panel(pd, sc, facet_by = "scheme", order = levels(b$chart), tag = "b")
  }
  pr <- pair_ratios(b, "chart", keys = "scheme")
  band <- band_from_draws(cd, "scheme")
  pa <- pa + labs(tag = "a")
  top <- if (is.null(pb)) pa else (pa | pb) + plot_layout(widths = c(1, 1))
  fig <- top
  save_pdf(fig, file.path(fig_dir, "fig_stats_mlip_bands.pdf"), FIG_DOUBLE_CM, 8.5)
}

fig_small_neb <- function(data, fit_dir, fig_dir) {
  s <- data$small
  dc <- read_draws(fit_dir, "small_calls")
  if (is.null(s) || is.null(dc)) return(invisible(NULL))
  cd <- dc$contrast_draws |> filter(stratum == "all" | !any(stratum == "all"))
  pa <- ratio_panel(cd, xlab = "Force calls relative to Cartesian (ratio)")
  ds <- read_draws(fit_dir, "small_succ")
  pb <- if (!is.null(ds)) success_panel(ds$prob_draws, ds$contrast_draws, order = levels(s$chart), tag = "b") else NULL
  pr <- pair_ratios(s, "chart")
  pc <- pairs_panel(pr, task_order(s), band = band_from_draws(cd), ylab = "Force calls relative to Cartesian") +
    labs(tag = if (is.null(pb)) "b" else "c")
  pa <- pa + labs(tag = "a")
  top <- if (is.null(pb)) pa else (pa | pb)
  fig <- (top / pc) + plot_layout(heights = c(1, 1.4))
  save_pdf(fig, file.path(fig_dir, "fig_stats_small_neb.pdf"), FIG_DOUBLE_CM, 15)
}

fig_rgmin <- function(data, fit_dir, fig_dir) {
  r <- data$rgmin
  dm <- read_draws(fit_dir, "rgmin_calls_main")
  if (is.null(r) || is.null(dm)) return(invisible(NULL))
  cd_main <- dm$contrast_draws |> filter(stratum == "all")
  df <- read_draws(fit_dir, "rgmin_calls_full")
  cd <- if (!is.null(df)) df$contrast_draws |> filter(stratum != "all") |> mutate(backend = stratum) else NULL
  pa <- ratio_panel(cd_main, xlab = "Force calls relative to Euclidean L-BFGS (ratio)", single_fill = "#9AA5AE")
  if (!is.null(cd)) {
    cd$level <- factor(cd$level, levels = rev(unique(cd_main$level)))
    cd$ratio <- exp(cd$log_ratio)
    # Per-backend estimates from the interaction model, below the pooled slab.
    for (k in seq_along(unique(cd$backend))) {
      bk <- unique(cd$backend)[k]
      pa <- pa + stat_pointinterval(data = cd[cd$backend == bk, ], aes(x = ratio, y = level, colour = backend),
                                    inherit.aes = FALSE, .width = 0.95, point_size = 0.7,
                                    interval_size_range = c(0.3, 0.6),
                                    position = position_nudge(y = -0.12 - 0.14 * (k - 1)))
    }
    pa <- pa + scale_colour_manual(values = c("UMA-S-1.1" = "#D81B60", "PET-MAD" = "#1E88E5"),
                                   name = "Interaction model, per MLIP") +
      labs(subtitle = "Slab: pooled main-effects model") +
      theme(legend.position = "top", plot.subtitle = element_text(size = rel(0.9), colour = "grey25"))
  }
  pr <- pair_ratios(r, "solver")
  pr$ref_barrier <- NA_real_
  rr <- r |> mutate(ref_barrier = NA_real_)
  pb <- pairs_panel(pr, task_order(rr), band = band_from_draws(cd_main),
                    ylab = "Force calls relative to Euclidean L-BFGS") + labs(tag = "b")
  pa <- pa + labs(tag = "a")
  fig <- (pa / pb) + plot_layout(heights = c(1, 1.3))
  save_pdf(fig, file.path(fig_dir, "fig_stats_rgmin.pdf"), FIG_DOUBLE_CM, 17)
}

fig_tangent <- function(data, fit_dir, fig_dir) {
  t <- data$tangent
  dc <- read_draws(fit_dir, "tangent_calls")
  if (is.null(t) || is.null(dc)) return(invisible(NULL))
  pa <- ratio_panel(dc$contrast_draws, xlab = "Force calls relative to improved + EW-high (ratio)")
  ds <- read_draws(fit_dir, "tangent_succ")
  pb <- if (!is.null(ds)) success_panel(ds$prob_draws, ds$contrast_draws, order = levels(t$variant), tag = "b") else NULL
  pr <- pair_ratios(t, "variant")
  pc <- pairs_panel(pr, task_order(t), band = band_from_draws(dc$contrast_draws),
                    ylab = "Force calls relative to improved + EW-high") + labs(tag = if (is.null(pb)) "b" else "c")
  pa <- pa + labs(tag = "a")
  top <- if (is.null(pb)) pa else (pa | pb)
  fig <- (top / pc) + plot_layout(heights = c(1, 1.3))
  save_pdf(fig, file.path(fig_dir, "fig_stats_tangent.pdf"), FIG_DOUBLE_CM, 15)
}

fig_gpridge <- function(data, fit_dir, fig_dir) {
  g <- data$gpridge
  dc <- read_draws(fit_dir, "gpr_calls")
  if (is.null(g) || is.null(dc)) return(invisible(NULL))
  dw <- read_draws(fit_dir, "gpr_wall_size")
  cd <- dc$contrast_draws |> mutate(outcome = "Oracle calls")
  if (!is.null(dw)) cd <- bind_rows(cd, dw$contrast_draws |> mutate(outcome = "Wall time (mean size)"))
  pa <- ratio_panel(cd, fill_by = "outcome", xlab = "Change relative to pairwise GPRidge (ratio)",
                    fill_values = c("Oracle calls" = "#004D40", "Wall time (mean size)" = "#E69F00")) +
    theme(legend.position = "top")
  pb <- NULL
  fw <- read_fit(fit_dir, "gpr_wall_size")
  if (!is.null(fw)) {
    ok <- g |> filter(success == 1)
    nn <- exp(seq(log(min(ok$n_atoms)), log(max(ok$n_atoms)), length.out = 40))
    grid <- expand.grid(arm = levels(droplevels(ok$arm)), n_atoms = nn, stringsAsFactors = FALSE)
    grid$log_n_c <- log(grid$n_atoms) - mean(log(ok$n_atoms))
    grid$arm <- factor(grid$arm, levels = levels(droplevels(ok$arm)))
    lp <- posterior_linpred(fw, newdata = grid, re_formula = NA)
    ref <- levels(grid$arm)[1]
    rows <- list()
    for (n in nn) {
      i0 <- which(grid$n_atoms == n & grid$arm == ref)
      for (i in which(grid$n_atoms == n & grid$arm != ref)) {
        rows[[length(rows) + 1]] <- tibble(n_atoms = n, level = as.character(grid$arm[i]),
                                           ratio = exp(lp[, i] - lp[, i0]))
      }
    }
    wr <- bind_rows(rows)
    obs <- pair_ratios(ok |> mutate(calls = wall_s), "arm") |> select(task, level, ratio, n_atoms)
    lv <- unique(wr$level)
    pb <- ggplot(wr, aes(x = n_atoms, y = ratio)) +
      stat_lineribbon(aes(fill = level, colour = level), .width = c(0.66, 0.95), alpha = 0.25, linewidth = 0.5) +
      geom_point(data = obs, aes(colour = level), size = 0.9, alpha = 0.8) +
      geom_hline(yintercept = 1, linetype = "dashed", colour = "grey35", linewidth = 0.35) +
      scale_x_log10(breaks = c(3, 4, 6, 8, 10, 12, 16)) +
      scale_y_log10(labels = function(x) format(x, drop0trailing = TRUE)) +
      scale_fill_manual(values = level_colours(lv), guide = "none") +
      scale_colour_manual(values = level_colours(lv), name = NULL) +
      labs(x = "Atoms", y = "Wall time relative to pairwise") + theme_stats() +
      theme(legend.position = "top", legend.direction = "vertical")
  }
  gg <- g |> filter(success == 1) |> mutate(ref_barrier = NA_real_)
  pr <- pair_ratios(gg, "arm")
  pc <- pairs_panel(pr, task_order(gg), band = band_from_draws(dc$contrast_draws),
                    ylab = "Oracle calls relative to pairwise") + labs(tag = if (is.null(pb)) "b" else "c")
  pa <- pa + labs(tag = "a")
  if (!is.null(pb)) pb <- pb + labs(tag = "b")
  top <- if (is.null(pb)) pa else (pa | pb)
  fig <- (top / pc) + plot_layout(heights = c(1, 1.2))
  save_pdf(fig, file.path(fig_dir, "fig_stats_gpridge.pdf"), FIG_DOUBLE_CM, 15)
}

fig_rotation <- function(data, fit_dir, fig_dir) {
  ro <- data$rotation
  if (is.null(ro)) return(invisible(NULL))
  ds <- read_draws(fit_dir, "rot_succ")
  pa <- if (!is.null(ds)) success_panel(ds$prob_draws, ds$contrast_draws, order = levels(ro$method), tag = "a") else NULL
  fc <- read_fit(fit_dir, "rot_calls")
  pb <- NULL
  if (!is.null(fc)) {
    ok <- droplevels(ro |> filter(success == 1))
    grid <- data.frame(method = factor(levels(ok$method), levels = levels(ok$method)),
                       system = levels(ok$system)[1])
    sh <- posterior_linpred(fc, newdata = grid, re_formula = NA, dpar = "shape", transform = TRUE)
    cv <- bind_rows(lapply(seq_len(nrow(grid)), function(i)
      tibble(.draw = seq_len(nrow(sh)), level = as.character(grid$method[i]), cv = 1 / sqrt(sh[, i]))))
    lv <- levels(ok$method)
    cv$level <- factor(cv$level, levels = rev(lv))
    pb <- ggplot(cv, aes(x = cv, y = level, fill = level)) +
      stat_halfeye(.width = c(0.66, 0.95), point_interval = "median_qi", slab_alpha = 0.65,
                   point_size = 1.1, interval_size_range = c(0.5, 1.4), normalize = "groups") +
      scale_fill_manual(values = level_colours(lv), guide = "none") +
      scale_x_log10(labels = function(x) format(x, drop0trailing = TRUE)) +
      labs(x = "Angle-to-angle CV of force calls (1/sqrt(shape))", y = NULL,
           tag = if (is.null(pa)) "a" else "b") + theme_stats()
  }
  lv <- levels(ro$method)
  pc <- ggplot(ro, aes(x = angle_deg, y = calls, colour = method)) +
    geom_line(data = ro |> filter(success == 1), linewidth = 0.35, alpha = 0.6) +
    geom_point(aes(shape = ifelse(success == 1, "succeeded", "failed or other saddle")), size = 1.4, stroke = 0.6) +
    scale_shape_manual(values = c("succeeded" = 16, "failed or other saddle" = 4), name = NULL) +
    scale_colour_manual(values = level_colours(lv), name = NULL) +
    scale_x_continuous(breaks = seq(0, 180, 30)) + scale_y_log10() +
    facet_wrap(vars(task_label(as.character(system))), nrow = 1) +
    labs(x = "Endpoint rotation (degrees)", y = "Force calls",
         tag = letters[1 + (!is.null(pa)) + (!is.null(pb))]) + theme_stats() +
    theme(legend.position = "bottom")
  top <- if (is.null(pa)) pb else if (is.null(pb)) pa else (pa | pb)
  fig <- (top / pc) + plot_layout(heights = c(1, 1.1))
  save_pdf(fig, file.path(fig_dir, "fig_stats_rotation.pdf"), FIG_DOUBLE_CM, 13)
}

fig_ppc <- function(specs, fit_dir, fig_dir) {
  ps <- list()
  for (s in specs) {
    if (!isTRUE(s$primary)) next
    f <- read_fit(fit_dir, s$name)
    if (is.null(f)) next
    set.seed(STATS_SEED)
    p <- if (s$outcome == "success") {
      pp_check(f, type = "bars", ndraws = 200)
    } else {
      pp_check(f, type = "ecdf_overlay", ndraws = 100) + scale_x_log10()
    }
    ps[[s$name]] <- p + ggtitle(s$name) + theme_stats(base_size = 6) + theme(legend.position = "none")
  }
  if (!length(ps)) return(invisible(NULL))
  fig <- wrap_plots(ps, ncol = 3)
  nr <- ceiling(length(ps) / 3)
  save_pdf(fig, file.path(fig_dir, "fig_stats_ppc.pdf"), FIG_DOUBLE_CM, 4.5 * nr)
}

fig_trace <- function(specs, fit_dir, fig_dir) {
  ps <- list()
  for (s in specs) {
    if (!isTRUE(s$primary)) next
    f <- read_fit(fit_dir, s$name)
    if (is.null(f)) next
    vars <- grep("^(b_|sd_)", variables(f), value = TRUE)
    vars <- vars[!grepl("^b_shape_", vars)][1:min(4, length(vars))]
    arr <- as.array(f)
    arr <- arr[seq(1, dim(arr)[1], by = 20), , , drop = FALSE]  # thinned for display only
    ps[[s$name]] <- bayesplot::mcmc_trace(arr, pars = vars, facet_args = list(nrow = 1)) +
      ggtitle(s$name) + theme_stats(base_size = 5.5) + theme(legend.position = "none")
  }
  if (!length(ps)) return(invisible(NULL))
  fig <- wrap_plots(ps, ncol = 1)
  save_pdf(fig, file.path(fig_dir, "fig_stats_trace.pdf"), FIG_DOUBLE_CM, 3.2 * length(ps))
}

make_figures <- function(data, specs, fit_dir, fig_dir) {
  bayesplot::color_scheme_set("teal")
  register_level_colours(data)
  fns <- list(fig_bands = fig_bands, fig_small_neb = fig_small_neb, fig_rgmin = fig_rgmin,
              fig_tangent = fig_tangent, fig_rotation = fig_rotation)
  for (nm in names(fns)) {
    tryCatch(fns[[nm]](data, fit_dir, fig_dir), error = function(e) message(nm, " failed: ", conditionMessage(e)))
  }
  tryCatch(fig_ppc(specs, fit_dir, fig_dir), error = function(e) message("fig_ppc failed: ", conditionMessage(e)))
  tryCatch(fig_trace(specs, fit_dir, fig_dir), error = function(e) message("fig_trace failed: ", conditionMessage(e)))
}
