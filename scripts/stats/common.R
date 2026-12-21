# Shared settings for the Bayesian hierarchical analysis of the benchmark CSVs.
#
# Families, priors and sampler settings follow the analysis of dimer rotation
# variants in Goswami et al., AIP Advances 15, 2025 (doi:10.1063/5.0283639):
# negative binomial GLMMs (log link) for force calls, Bernoulli GLMMs (logit
# link) for success, a random intercept per task, and effects reported on the
# multiplicative scale (ratios and odds ratios) with 95% credible intervals.

suppressPackageStartupMessages({
  library(brms)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(ggdist)
  library(posterior)
  library(loo)
  library(patchwork)
})

STATS_SEED <- 1995L
STATS_CHAINS <- 4L
STATS_ITER <- 4000L
STATS_WARMUP <- 1000L
STATS_ADAPT_DELTA <- 0.99
BARRIER_TOL_EV <- 0.05

# Weakly informative priors (stated in the paper's Methods):
#   b          ~ Normal(0, 1)            fixed effects on the link scale
#   Intercept  ~ Student-t(3, 0, 2.5)
#   sd         ~ Exponential(1)          random-intercept standard deviation
#   shape      ~ Gamma(0.01, 0.01)       negative-binomial shape (brms default)
#   b (shape)  ~ Normal(0, 0.5)          when the shape has its own predictors
#   sigma      ~ Exponential(1)          lognormal scale
stats_priors <- function(family, shape_submodel = FALSE) {
  pr <- c(
    prior(normal(0, 1), class = "b"),
    prior(student_t(3, 0, 2.5), class = "Intercept"),
    prior(exponential(1), class = "sd")
  )
  fam <- family$family
  if (fam == "negbinomial") {
    if (shape_submodel) {
      pr <- c(pr, prior(normal(0, 0.5), class = "b", dpar = "shape"))
    } else {
      pr <- c(pr, prior(gamma(0.01, 0.01), class = "shape"))
    }
  } else if (fam == "lognormal") {
    pr <- c(pr, prior(exponential(1), class = "sigma"))
  }
  pr
}

# The pieces brms hands to Stan for one model: the program and its data.
stan_inputs <- function(spec, data) {
  pr <- stats_priors(spec$family, isTRUE(spec$shape_submodel))
  list(
    code = make_stancode(spec$formula, data = data, family = spec$family, prior = pr,
                         save_pars = save_pars(all = TRUE)),
    data = make_standata(spec$formula, data = data, family = spec$family, prior = pr)
  )
}

# Compile each distinct Stan program once. Models that share a likelihood and
# a random-effect structure share a program. The programs compile side by
# side in separate R processes and are kept under fit_dir/programs, so a
# rerun compiles only what changed and no compiler runs in a sampling worker.
compile_programs <- function(specs, fit_dir, n_parallel = 6) {
  codes <- vapply(specs, function(s) as.character(stan_inputs(s, s$data)$code), "")
  keys <- vapply(codes, rlang::hash, "")
  dir <- file.path(fit_dir, "programs")
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  path <- function(k) file.path(dir, paste0(k, ".rds"))
  todo <- Filter(function(k) !file.exists(path(k)), unique(keys))
  if (length(todo)) {
    message("compiling ", length(todo), " Stan program(s)")
    cl <- parallel::makeCluster(min(n_parallel, length(todo)), type = "PSOCK")
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterMap(cl, function(code, file) {
      saveRDS(rstan::stan_model(model_code = code, auto_write = FALSE), file)
      NULL
    }, codes[match(todo, keys)], vapply(todo, path, ""))
  }
  list(programs = setNames(lapply(unique(keys), function(k) readRDS(path(k))), unique(keys)), keys = keys)
}

# Sample a precompiled program and wrap the draws as a brmsfit. The fit is
# cached on disk and reused while the program, the data and the sampler
# settings are unchanged.
fit_model <- function(spec, data, fit_dir, program) {
  dir.create(fit_dir, recursive = TRUE, showWarnings = FALSE)
  inp <- stan_inputs(spec, data)
  key <- rlang::hash(list(as.character(inp$code), unclass(inp$data), STATS_CHAINS, STATS_ITER, STATS_WARMUP,
                          STATS_SEED, STATS_ADAPT_DELTA))
  file <- file.path(fit_dir, paste0(spec$name, ".rds"))
  if (file.exists(file)) {
    old <- readRDS(file)
    if (identical(attr(old, "stats_key"), key)) return(old)
  }
  fit <- brm(
    formula = spec$formula,
    data = data,
    family = spec$family,
    prior = stats_priors(spec$family, isTRUE(spec$shape_submodel)),
    save_pars = save_pars(all = TRUE),
    empty = TRUE
  )
  fit$fit <- rstan::sampling(
    program,
    data = inp$data,
    chains = STATS_CHAINS,
    iter = STATS_ITER,
    warmup = STATS_WARMUP,
    cores = STATS_CHAINS,
    seed = STATS_SEED,
    control = list(adapt_delta = STATS_ADAPT_DELTA, max_treedepth = 12),
    refresh = 0
  )
  fit <- rename_pars(fit)
  attr(fit, "stats_key") <- key
  saveRDS(fit, file)
  fit
}

# Figure style: matches the Python figures (Helvetica, Nature Computational
# Science widths, 5.5--8.5 pt text) and the AIP Advances posterior plots.
FIG_SINGLE_CM <- 8.9
FIG_DOUBLE_CM <- 17.8
cm_in <- function(x) x / 2.54

theme_stats <- function(base_size = 7) {
  theme_bw(base_size = base_size, base_family = "Helvetica") +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "#e6e3dd", linewidth = 0.3),
      panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.5),
      strip.background = element_rect(colour = NA, fill = "white"),
      strip.text = element_text(face = "bold", size = rel(1)),
      axis.title = element_text(size = rel(1)),
      axis.text = element_text(size = rel(0.9), colour = "black"),
      legend.title = element_text(face = "italic", size = rel(0.95)),
      legend.text = element_text(size = rel(0.9)),
      legend.key.size = unit(0.35, "cm"),
      plot.tag = element_text(face = "bold", size = rel(1.2)),
      plot.title = element_text(size = rel(1), face = "bold", hjust = 0)
    )
}

# Colour-blind-safe palette (bayescomp / Okabe-Ito family).
PAL_CHART <- c(
  "Cartesian" = "#4E5D6C",
  "SOAP" = "#004D40",
  "ACE" = "#1E88E5",
  "Morse-pair" = "#E69F00",
  "SOAP (mean)" = "#009E73",
  "Inverse distance" = "#5E35B1"
)
PAL_GROUP <- c("#D81B60", "#1E88E5", "#004D40", "#E69F00", "#5E35B1", "#009E73", "#FF655D", "#4E5D6C")

save_pdf <- function(plot, path, width_cm, height_cm) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  ggsave(path, plot, width = cm_in(width_cm), height = cm_in(height_cm),
         device = grDevices::cairo_pdf, family = "Helvetica")
  invisible(path)
}

ratio_breaks <- function(lims) {
  cand <- c(0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 4, 5, 10, 20, 50, 100)
  cand[cand >= lims[1] & cand <= lims[2]]
}
