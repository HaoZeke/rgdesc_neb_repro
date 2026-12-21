# Model registry, fitting, and posterior summaries.
#
# Each spec names one brms model. `focal` is the factor whose levels are
# compared against its first (reference) level; `by` lists factors within
# whose levels the contrast is also reported. `group` ties together the
# candidate fixed-effect structures that LOO compares.

nb <- negbinomial(link = "log")
bern <- bernoulli(link = "logit")
lnorm <- lognormal()

has_failures <- function(d) {
  !is.null(d) && sum(d$success == 0) >= 2 && sum(d$success == 1) >= 2
}

model_specs <- function(data) {
  specs <- list()
  add <- function(...) specs[[length(specs) + 1]] <<- list(...)

  b <- data$band
  if (!is.null(b)) {
    ok <- b |> filter(success == 1)
    two_scheme <- nlevels(droplevels(b$scheme)) > 1
    two_mlip <- nlevels(droplevels(b$mlip)) > 1
    rhs_main <- c("chart", if (two_scheme) "scheme", if (two_mlip) "mlip")
    f_main <- paste("calls ~", paste(rhs_main, collapse = " + "), "+ (1 | task)")
    f_int <- paste("calls ~ chart *", paste(c(if (two_scheme) "scheme", if (two_mlip) "mlip"), collapse = " * "),
                   "+ (1 | task)")
    f_mid <- paste("calls ~ chart * (", paste(c(if (two_scheme) "scheme", if (two_mlip) "mlip"), collapse = " + "),
                   ") + (1 | task)")
    by <- c(if (two_scheme) "scheme", if (two_mlip) "mlip")
    add(name = "band_calls_main", dataset = "band", data = ok, family = nb, formula = bf(as.formula(f_main)),
        focal = "chart", by = by, group = "band_calls", outcome = "calls")
    # The same fit also gives each scheme against CI-NEB within one chart. The
    # Cartesian rows of the metric scheme repeat the Cartesian OCI-NEB runs
    # (prep_band), so that cell has no contrast of its own.
    add(name = "band_calls_chartx", dataset = "band", data = ok, family = nb, formula = bf(as.formula(f_mid)),
        focal = "chart", by = by, group = "band_calls", outcome = "calls", primary = TRUE,
        cross = if (two_scheme) "scheme" else NULL,
        cross_skip = list(c("Cartesian", "Metric OCI-NEB")))
    add(name = "band_calls_full", dataset = "band", data = ok, family = nb, formula = bf(as.formula(f_int)),
        focal = "chart", by = by, group = "band_calls", outcome = "calls")
    if (has_failures(b)) {
      s_main <- paste("success ~", paste(rhs_main, collapse = " + "), "+ (1 | task)")
      s_int <- paste("success ~ chart *", if (two_scheme) "scheme" else "1",
                     if (two_mlip) "+ mlip" else "", "+ (1 | task)")
      add(name = "band_succ_main", dataset = "band", data = b, family = bern, formula = bf(as.formula(s_main)),
          focal = "chart", by = by, group = "band_succ", outcome = "success")
      add(name = "band_succ_full", dataset = "band", data = b, family = bern, formula = bf(as.formula(s_int)),
          focal = "chart", by = by, group = "band_succ", outcome = "success", primary = TRUE)
    }
  }

  s <- data$small
  if (!is.null(s)) {
    two_src <- nlevels(droplevels(s$source)) > 1
    f <- paste("calls ~ chart", if (two_src) "+ source", "+ (1 | task)")
    add(name = "small_calls", dataset = "small", data = s |> filter(success == 1), family = nb,
        formula = bf(as.formula(f)), focal = "chart", by = if (two_src) "source" else character(),
        group = "small_calls", outcome = "calls", primary = TRUE)
    if (has_failures(s)) {
      add(name = "small_succ", dataset = "small", data = s, family = bern,
          formula = bf(success ~ chart + (1 | task)), focal = "chart", by = character(),
          group = "small_succ", outcome = "success", primary = TRUE)
    }
  }

  r <- data$rgmin
  if (!is.null(r)) {
    ok <- r |> filter(success == 1)
    add(name = "rgmin_calls_main", dataset = "rgmin", data = ok, family = nb,
        formula = bf(calls ~ solver + backend + (1 | task)), focal = "solver", by = "backend",
        group = "rgmin_calls", outcome = "calls", primary = TRUE)
    add(name = "rgmin_calls_full", dataset = "rgmin", data = ok, family = nb,
        formula = bf(calls ~ solver * backend + (1 | task)), focal = "solver", by = "backend",
        group = "rgmin_calls", outcome = "calls")
    if (has_failures(r)) {
      add(name = "rgmin_succ", dataset = "rgmin", data = r, family = bern,
          formula = bf(success ~ solver + (1 | task)), focal = "solver", by = character(),
          group = "rgmin_succ", outcome = "success", primary = TRUE)
    }
  }

  t <- data$tangent
  if (!is.null(t)) {
    two_mlip <- nlevels(droplevels(t$mlip)) > 1
    add(name = "tangent_calls", dataset = "tangent", data = t |> filter(success == 1), family = nb,
        formula = bf(as.formula(paste("calls ~ variant", if (two_mlip) "+ mlip", "+ (1 | task)"))),
        focal = "variant", by = character(), group = "tangent_calls", outcome = "calls", primary = TRUE)
    if (has_failures(t)) {
      add(name = "tangent_succ", dataset = "tangent", data = t, family = bern,
          formula = bf(success ~ variant + (1 | task)), focal = "variant", by = character(),
          group = "tangent_succ", outcome = "success", primary = TRUE)
    }
  }

  g <- data$gpridge
  if (!is.null(g)) {
    ok <- g |> filter(success == 1)
    add(name = "gpr_calls", dataset = "gpridge", data = ok, family = nb,
        formula = bf(calls ~ arm + (1 | task)), focal = "arm", by = character(),
        group = "gpr_calls", outcome = "calls", primary = TRUE)
    add(name = "gpr_calls_size", dataset = "gpridge", data = ok, family = nb,
        formula = bf(calls ~ arm * log_n_c + (1 | task)), focal = "arm", by = character(),
        covars = list(log_n_c = 0), group = "gpr_calls", outcome = "calls")
    add(name = "gpr_wall_main", dataset = "gpridge", data = ok, family = lnorm,
        formula = bf(wall_s ~ arm + log_n_c + (1 | task)), focal = "arm", by = character(),
        covars = list(log_n_c = 0), group = "gpr_wall", outcome = "wall")
    add(name = "gpr_wall_size", dataset = "gpridge", data = ok, family = lnorm,
        formula = bf(wall_s ~ arm * log_n_c + (1 | task)), focal = "arm", by = character(),
        covars = list(log_n_c = 0), group = "gpr_wall", outcome = "wall", primary = TRUE)
    if (has_failures(g)) {
      add(name = "gpr_succ", dataset = "gpridge", data = g, family = bern,
          formula = bf(success ~ arm + (1 | task)), focal = "arm", by = character(),
          group = "gpr_succ", outcome = "success", primary = TRUE)
    }
  }

  ro <- data$rotation
  if (!is.null(ro)) {
    add(name = "rot_calls", dataset = "rotation", data = ro |> filter(success == 1), family = nb,
        formula = bf(calls ~ method + (1 | system), shape ~ method), shape_submodel = TRUE,
        focal = "method", by = character(), group = "rot_calls", outcome = "calls", primary = TRUE)
    if (has_failures(ro)) {
      add(name = "rot_succ", dataset = "rotation", data = ro, family = bern,
          formula = bf(success ~ method + (1 | task)), focal = "method", by = character(),
          group = "rot_succ", outcome = "success", primary = TRUE)
    }
  }
  for (i in seq_along(specs)) {
    if (is.null(specs[[i]]$primary)) specs[[i]]$primary <- FALSE
    if (is.null(specs[[i]]$covars)) specs[[i]]$covars <- list()
    specs[[i]]$data <- droplevels(specs[[i]]$data)
  }
  specs
}

# ---------------------------------------------------------------- contrasts

contrast_grid <- function(spec) {
  d <- spec$data
  lv <- list()
  lv[[spec$focal]] <- levels(d[[spec$focal]])
  for (b in spec$by) lv[[b]] <- levels(d[[b]])
  # Factors in the model but not in focal/by are held at their first level.
  vars <- all.vars(spec$formula$formula)
  for (v in setdiff(vars, c(names(lv), "calls", "success", "wall_s", "task", "system", names(spec$covars)))) {
    if (is.factor(d[[v]])) lv[[v]] <- levels(d[[v]])[1]
  }
  g <- expand.grid(lv, stringsAsFactors = FALSE)
  for (nm in names(spec$covars)) g[[nm]] <- spec$covars[[nm]]
  for (v in names(lv)) g[[v]] <- factor(g[[v]], levels = levels(d[[v]]))
  g
}

# Draws of log ratios (log odds ratios for Bernoulli) of each focal level
# against the reference level, within each stratum of `by`, plus the average
# over strata ("all").
contrast_draws <- function(fit, spec) {
  g <- contrast_grid(spec)
  lp <- if (isTRUE(spec$shape_submodel)) {
    posterior_linpred(fit, newdata = g, re_formula = NA, dpar = "mu")
  } else {
    posterior_linpred(fit, newdata = g, re_formula = NA)
  }
  ref <- levels(spec$data[[spec$focal]])[1]
  strat <- if (length(spec$by)) do.call(paste, c(g[spec$by], sep = " | ")) else rep("all", nrow(g))
  out <- list()
  for (st in unique(strat)) {
    rows <- which(strat == st)
    r0 <- rows[g[[spec$focal]][rows] == ref]
    for (i in rows) {
      lvl <- as.character(g[[spec$focal]][i])
      if (lvl == ref) next
      out[[length(out) + 1]] <- tibble(.draw = seq_len(nrow(lp)), level = lvl, stratum = st,
                                       log_ratio = lp[, i] - lp[, r0])
    }
  }
  joint <- bind_rows(out)
  res <- joint
  if (length(spec$by) > 1) {
    parts <- strsplit(joint$stratum, " | ", fixed = TRUE)
    for (k in seq_along(spec$by)) {
      val <- vapply(parts, `[`, "", k)
      marg <- joint |> mutate(.val = val) |> group_by(.draw, level, .val) |>
        summarise(log_ratio = mean(log_ratio), .groups = "drop") |>
        transmute(.draw, level, stratum = .val, log_ratio)
      res <- bind_rows(res, marg)
    }
  }
  if (length(spec$by)) {
    avg <- joint |> group_by(.draw, level) |> summarise(log_ratio = mean(log_ratio), .groups = "drop") |>
      mutate(stratum = "all")
    res <- bind_rows(res, avg)
  }
  res
}

# Draws of log ratios of each level of the factor `spec$cross` against its
# first level, within one level of the focal factor and of the other `by`
# factors, plus the average over those other factors. The stratum names the
# focal level first. Cells with no runs on either side are left out.
cross_draws <- function(fit, spec) {
  x <- spec$cross
  g <- contrast_grid(spec)
  lp <- posterior_linpred(fit, newdata = g, re_formula = NA)
  ref <- levels(spec$data[[x]])[1]
  rest <- setdiff(spec$by, x)
  seen <- unique(paste(spec$data[[spec$focal]], spec$data[[x]], sep = " | "))
  skip <- vapply(spec$cross_skip %||% list(), paste, "", collapse = " | ")
  out <- list()
  for (i in seq_len(nrow(g))) {
    foc <- as.character(g[[spec$focal]][i])
    lvl <- as.character(g[[x]][i])
    cell <- paste(foc, lvl, sep = " | ")
    if (lvl == ref || cell %in% skip || !cell %in% seen || !paste(foc, ref, sep = " | ") %in% seen) next
    same <- g[[spec$focal]] == g[[spec$focal]][i] & g[[x]] == ref
    for (r in rest) same <- same & g[[r]] == g[[r]][i]
    r0 <- which(same)
    if (length(r0) != 1) stop("no unique reference cell for ", cell)
    others <- if (length(rest)) do.call(paste, c(lapply(rest, function(r) as.character(g[[r]][i])), sep = " | ")) else ""
    out[[length(out) + 1]] <- tibble(.draw = seq_len(nrow(lp)), level = lvl, focal = foc, others = others,
                                     log_ratio = lp[, i] - lp[, r0])
  }
  joint <- bind_rows(out)
  if (!nrow(joint)) return(NULL)
  res <- joint |> mutate(stratum = ifelse(nzchar(others), paste(focal, others, sep = " | "), focal))
  if (length(rest)) {
    avg <- joint |> group_by(.draw, level, focal) |> summarise(log_ratio = mean(log_ratio), .groups = "drop") |>
      mutate(stratum = focal)
    res <- bind_rows(res, avg)
  }
  res |> select(.draw, level, stratum, log_ratio)
}

# Summary rows of the cross contrasts, under the model name <model>_<factor>.
summarise_cross <- function(xd, spec) {
  summarise_contrasts(xd, spec) |>
    mutate(model = paste(spec$name, spec$cross, sep = "_"), reference = levels(spec$data[[spec$cross]])[1])
}

summarise_contrasts <- function(cd, spec) {
  cd |> group_by(level, stratum) |>
    summarise(median = exp(median(log_ratio)), lo = exp(quantile(log_ratio, 0.025)),
              hi = exp(quantile(log_ratio, 0.975)), p_below_1 = mean(log_ratio < 0), .groups = "drop") |>
    mutate(model = spec$name, outcome = spec$outcome,
           scale = ifelse(spec$outcome == "success", "odds_ratio", "ratio"),
           pct = 100 * (median - 1), pct_lo = 100 * (lo - 1), pct_hi = 100 * (hi - 1),
           fold = 1 / median, fold_lo = 1 / hi, fold_hi = 1 / lo,
           reference = levels(spec$data[[spec$focal]])[1]) |>
    relocate(model, outcome, scale, reference, level, stratum)
}

# Probabilists' Gauss-Hermite nodes and weights for Z ~ N(0, 1) via the
# symmetric tridiagonal Jacobi matrix (Golub-Welsch).
gh_normal_quad <- function(k = 31L) {
  j <- seq_len(k - 1L)
  off <- sqrt(j)
  mat <- matrix(0, nrow = k, ncol = k)
  mat[cbind(j, j + 1L)] <- off
  mat[cbind(j + 1L, j)] <- off
  eg <- eigen(mat, symmetric = TRUE)
  list(z = eg$values, w = eg$vectors[1L, ]^2)
}

# Population-averaged (marginal) success probability integrating over the
# task random intercept u_j ~ N(0, sigma_u^2) per posterior draw, avoiding
# the conditional-median (re_formula = NA) Jensen inflation when sigma_u > 0.
prob_draws <- function(fit, spec) {
  g <- contrast_grid(spec)
  eta <- posterior_linpred(fit, newdata = g, re_formula = NA)
  dr <- as_draws_matrix(fit)
  sd_cols <- grep("^sd_(task|system)__Intercept$", colnames(dr), value = TRUE)
  if (length(sd_cols) == 1L) {
    sd_u <- as.numeric(dr[, sd_cols])
    gh <- gh_normal_quad(31L)
    ep <- matrix(0, nrow = nrow(eta), ncol = ncol(eta))
    for (k in seq_along(gh$z)) {
      ep <- ep + gh$w[k] * plogis(eta + sd_u * gh$z[k])
    }
  } else {
    ep <- plogis(eta)
  }
  lab <- if (length(spec$by)) do.call(paste, c(g[spec$by], sep = " | ")) else rep("all", nrow(g))
  bind_rows(lapply(seq_len(nrow(g)), function(i) {
    tibble(.draw = seq_len(nrow(ep)), level = as.character(g[[spec$focal]][i]), stratum = lab[i], p = ep[, i])
  }))
}

# ----------------------------------------------------------- diagnostics

diag_table <- function(fit, spec) {
  dr <- as_draws_df(fit)
  vars <- grep("^(b_|sd_|shape|sigma|Intercept)", variables(dr), value = TRUE)
  sm <- summarise_draws(subset_draws(dr, variable = vars), "median", ~quantile(.x, c(0.025, 0.975)),
                        "rhat", "ess_bulk", "ess_tail")
  names(sm)[3:4] <- c("q2.5", "q97.5")
  np <- nuts_params(fit)
  ndiv <- sum(np$Value[np$Parameter == "divergent__"])
  sm |> mutate(model = spec$name, n_obs = nrow(spec$data), n_task = nlevels(droplevels(spec$data$task %||% spec$data$system)),
               divergences = ndiv, formula = paste(deparse(spec$formula$formula), collapse = ""),
               family = spec$family$family) |>
    relocate(model, family, formula, n_obs, n_task)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

# Plain PSIS-LOO. The comparison table reports the count of observations
# with Pareto k above 0.7 next to each estimate.
loo_of <- function(fit) loo(fit)

# ------------------------------------------------------------------ driver

run_models <- function(data, out_dir, fit_dir, n_parallel = 6) {
  specs <- model_specs(data)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  names(specs) <- vapply(specs, `[[`, "", "name")
  compiled <- compile_programs(specs, fit_dir, n_parallel)
  one <- function(spec) {
    set.seed(STATS_SEED)
    fit <- fit_model(spec, spec$data, fit_dir, compiled$programs[[compiled$keys[[spec$name]]]])
    cd <- contrast_draws(fit, spec)
    res <- list(name = spec$name, contrasts = summarise_contrasts(cd, spec), diag = diag_table(fit, spec),
                loo = loo_of(fit))
    xd <- if (!is.null(spec$cross)) cross_draws(fit, spec) else NULL
    if (!is.null(xd)) res$cross <- summarise_cross(xd, spec)
    if (spec$outcome == "success") {
      pd <- prob_draws(fit, spec)
      res$prob <- pd |> group_by(level, stratum) |>
        summarise(median = median(p), lo = quantile(p, 0.025), hi = quantile(p, 0.975), .groups = "drop") |>
        mutate(model = spec$name)
    }
    if (isTRUE(spec$shape_submodel)) {
      g <- contrast_grid(spec)
      sh <- posterior_linpred(fit, newdata = g, re_formula = NA, dpar = "shape", transform = TRUE)
      cv <- 1 / sqrt(sh)
      ref_i <- which(g[[spec$focal]] == levels(spec$data[[spec$focal]])[1])[1]
      res$shape <- bind_rows(lapply(seq_len(nrow(g)), function(i) tibble(
        model = spec$name, level = as.character(g[[spec$focal]][i]),
        cv_median = median(cv[, i]), cv_lo = quantile(cv[, i], 0.025), cv_hi = quantile(cv[, i], 0.975),
        cv_ratio_to_ref = median(cv[, ref_i] / cv[, i]),
        cv_ratio_lo = quantile(cv[, ref_i] / cv[, i], 0.025),
        cv_ratio_hi = quantile(cv[, ref_i] / cv[, i], 0.975))))
    }
    saveRDS(list(contrast_draws = cd, prob_draws = if (spec$outcome == "success") pd else NULL, cross_draws = xd),
            file.path(fit_dir, paste0(spec$name, "_draws.rds")))
    res
  }
  # One model at a time: each fit already runs its chains in parallel, and a
  # forked pool around Stan and its summaries has hung on shared state.
  res <- lapply(specs, function(s) tryCatch(one(s), error = function(e) {
    message("model ", s$name, " failed: ", conditionMessage(e)); list(name = s$name, error = conditionMessage(e))
  }))
  names(res) <- vapply(specs, `[[`, "", "name")
  failed <- Filter(function(r) !is.null(r$error), res)
  if (length(failed)) stop("models failed: ", paste(names(failed), collapse = ", "))

  write_csv(bind_rows(c(lapply(res, `[[`, "contrasts"), lapply(res, `[[`, "cross"))),
            file.path(out_dir, "effects.csv"))
  write_csv(bind_rows(lapply(res, `[[`, "diag")), file.path(out_dir, "diagnostics.csv"))
  write_csv(bind_rows(lapply(res, `[[`, "prob")), file.path(out_dir, "success_prob.csv"))
  write_csv(bind_rows(lapply(res, `[[`, "shape")), file.path(out_dir, "shape_cv.csv"))

  # LOO comparison within each group of candidate structures.
  groups <- split(specs, vapply(specs, `[[`, "", "group"))
  loo_rows <- list()
  for (gname in names(groups)) {
    nm <- vapply(groups[[gname]], `[[`, "", "name")
    loos <- lapply(nm, function(n) res[[n]]$loo)
    names(loos) <- nm
    pk <- vapply(loos, function(l) sum(l$diagnostics$pareto_k > 0.7), 0)
    elpd <- vapply(loos, function(l) l$estimates["elpd_loo", "Estimate"], 0)
    se <- vapply(loos, function(l) l$estimates["elpd_loo", "SE"], 0)
    if (length(nm) > 1) {
      # Same quantities as loo::loo_compare, computed from the pointwise elpd so
      # the model names survive whatever row labels loo_compare returns.
      pw <- sapply(loos, function(l) l$pointwise[, "elpd_loo"])
      best <- names(which.max(elpd))
      d <- pw - pw[, best]
      loo_rows[[gname]] <- tibble(group = gname, model = nm, elpd_diff = colSums(d),
                                  se_diff = sqrt(nrow(pw) * apply(d, 2, var)),
                                  elpd_loo = elpd, elpd_se = se, n_pareto_k_gt_0.7 = pk) |>
        arrange(desc(elpd_diff))
    } else {
      loo_rows[[gname]] <- tibble(group = gname, model = nm, elpd_diff = 0, se_diff = 0,
                                  elpd_loo = elpd, elpd_se = se, n_pareto_k_gt_0.7 = pk)
    }
  }
  write_csv(bind_rows(loo_rows), file.path(out_dir, "loo.csv"))
  write_csv(tibble(model = vapply(specs, `[[`, "", "name"),
                   dataset = vapply(specs, `[[`, "", "dataset"),
                   outcome = vapply(specs, `[[`, "", "outcome"),
                   primary = vapply(specs, `[[`, TRUE, "primary"),
                   family = vapply(specs, function(s) s$family$family, ""),
                   formula = vapply(specs, function(s) paste(deparse(s$formula$formula), collapse = ""), ""),
                   n_obs = vapply(specs, function(s) nrow(s$data), 0L)),
            file.path(out_dir, "models.csv"))
  invisible(list(specs = specs, results = res))
}
