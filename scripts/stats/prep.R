# Read results/csv/*.csv into tidy frames, one per analysis.
#
# Every reader takes the CSV directory and returns NULL when its input is
# absent, so the whole analysis reruns unchanged on regenerated CSVs.
#
# A run "succeeds" when it converged to an index-1 saddle whose barrier lies
# within BARRIER_TOL_EV of the task's reference barrier (the median barrier of
# all converged runs on that task). This marks a converged band on a
# different saddle, such as the dissociated Cartesian Claisen saddle on
# UMA-S-1.1, as a failure. Force calls are modelled on successful runs only.

read_opt <- function(csv_dir, name) {
  p <- file.path(csv_dir, paste0(name, ".csv"))
  if (!file.exists(p)) return(NULL)
  readr::read_csv(p, show_col_types = FALSE, na = c("", "NA", "NaN", "nan"),
                  guess_max = 10000)
}

as_bool <- function(x) {
  if (is.logical(x)) return(!is.na(x) & x)
  tolower(trimws(as.character(x))) %in% c("true", "t", "1", "yes")
}

chart_label <- function(d) {
  lab <- c(none = "Cartesian", soap = "SOAP", ace = "ACE", morse_pair = "Morse-pair",
           soap_mean = "SOAP (mean)", inv_dist = "Inverse distance")
  out <- unname(lab[as.character(d)])
  ifelse(is.na(out), as.character(d), out)
}

mlip_label <- function(system) {
  pre <- sub("_.*$", "", system)
  dplyr::case_when(pre == "uma" ~ "UMA-S-1.1", pre == "metatomic" ~ "PET-MAD",
                   pre == "xtb" ~ "GFN2-xTB", TRUE ~ "model")
}

reaction_key <- function(s) {
  s <- sub("^(uma|metatomic|xtb)_", "", s)
  s <- sub("_rot[0-9]+$", "", s)
  sub("^[0-9]+_", "", s)
}

# n_atoms per reaction, gathered from every CSV that records it.
atom_lookup <- function(csv_dir) {
  srcs <- list(
    c("rgmin_descriptor_relax", "system"),
    c("gpridge_descriptors_all_uma", "label"),
    c("descriptor_tangent_ablation", "system"),
    c("sylvester_minmode_verify", "system")
  )
  out <- list()
  for (s in srcs) {
    d <- read_opt(csv_dir, s[1])
    if (is.null(d) || !all(c(s[2], "n_atoms") %in% names(d))) next
    out[[s[1]]] <- tibble(key = reaction_key(d[[s[2]]]), n_atoms = as.numeric(d$n_atoms))
  }
  if (!length(out)) return(tibble(key = character(), n_atoms = numeric()))
  bind_rows(out) |> distinct(key, .keep_all = TRUE)
}

# Success flag and reference barrier per task.
flag_success <- function(d, barrier_col = "barrier", check_barrier = TRUE) {
  d$converged <- as_bool(d$converged)
  bar <- suppressWarnings(as.numeric(d[[barrier_col]]))
  d$barrier_num <- bar
  d <- d |>
    group_by(task) |>
    mutate(ref_barrier = suppressWarnings(stats::median(barrier_num[converged], na.rm = TRUE))) |>
    ungroup()
  idx_ok <- if ("saddle_index" %in% names(d)) {
    si <- suppressWarnings(as.numeric(d$saddle_index))
    is.na(si) | si == 1
  } else TRUE
  bar_ok <- if (check_barrier) {
    !is.na(d$barrier_num) & is.finite(d$ref_barrier) &
      abs(d$barrier_num - d$ref_barrier) <= BARRIER_TOL_EV
  } else TRUE
  d$success <- as.integer(d$converged & idx_ok & bar_ok)
  d
}

add_covariates <- function(d, atoms) {
  d$rkey <- reaction_key(d$task_system)
  d <- left_join(d, atoms, by = c("rkey" = "key"))
  d
}

# CI-NEB (mlip_neb) and OCI-NEB (mlip_ocineb) on the two foundation MLIPs.
prep_band <- function(csv_dir, atoms) {
  ci <- read_opt(csv_dir, "mlip_neb")
  if (is.null(ci)) return(NULL)
  ci <- ci |> filter(method != "cartesian_kabsch") |> mutate(scheme = "CI-NEB")
  oci <- read_opt(csv_dir, "mlip_ocineb")
  keep <- c("system", "descriptor", "converged", "force_calls", "barrier", "saddle_index", "scheme")
  parts <- list(ci |> mutate(saddle_index = as.character(saddle_index)) |> select(any_of(keep)))
  if (!is.null(oci)) {
    # A Riemannian band can hand off to a Euclidean climbing-image search or to
    # one run in the band's own metric. The Cartesian run is the reference of both.
    metric <- grepl("_metric_ocineb$", oci$method)
    oci <- oci |> mutate(scheme = ifelse(metric, "Metric OCI-NEB", "OCI-NEB"),
                         saddle_index = as.character(saddle_index))
    parts[[2]] <- oci |> select(any_of(keep))
    if (any(metric)) {
      parts[[3]] <- oci |> filter(method == "cartesian_ocineb") |>
        mutate(scheme = "Metric OCI-NEB") |> select(any_of(keep))
    }
  }
  d <- bind_rows(parts) |>
    mutate(task = system, task_system = system,
           chart = chart_label(descriptor), mlip = mlip_label(system))
  d <- flag_success(d)
  d <- add_covariates(d, atoms)
  lv <- c("Cartesian", setdiff(intersect(names(PAL_CHART), unique(d$chart)), "Cartesian"))
  d |> mutate(chart = factor(chart, levels = lv),
              scheme = factor(scheme, levels = intersect(c("CI-NEB", "OCI-NEB", "Metric OCI-NEB"), unique(scheme))),
              mlip = factor(mlip, levels = intersect(c("UMA-S-1.1", "PET-MAD"), unique(mlip))),
              task = factor(task), calls = as.integer(round(force_calls)))
}

# GFN2-xTB reactions and the model systems (Morse HCN, LJ7, Cu(100)), L-BFGS bands.
prep_small_neb <- function(csv_dir, atoms) {
  parts <- list()
  x <- read_opt(csv_dir, "xtb_neb")
  if (!is.null(x)) {
    x <- x |> filter(method != "cartesian_kabsch") |>
      mutate(task = paste(system, init_kind, sep = ":"), task_system = system, source = "GFN2-xTB")
    parts$xtb <- flag_success(x, check_barrier = TRUE)
  }
  m <- read_opt(csv_dir, "neb_comparison")
  if (!is.null(m)) {
    m <- m |> filter(method != "cartesian_kabsch", optimizer == "lbfgs") |>
      mutate(task = paste(system, init_kind, sep = ":"), task_system = system, source = "Model surfaces")
    # Model surfaces (LJ7) have several legitimate index-1 saddles; success is
    # a converged index-1 saddle without a barrier match.
    parts$model <- flag_success(m, check_barrier = FALSE)
  }
  if (!length(parts)) return(NULL)
  d <- bind_rows(lapply(parts, function(p) p |> mutate(saddle_index = as.character(saddle_index)))) |>
    mutate(chart = chart_label(descriptor))
  # Charts with fewer than three runs carry no estimable effect.
  keep <- names(which(table(d$chart) >= 3))
  d <- d |> filter(chart %in% keep)
  d <- add_covariates(d, atoms)
  lv <- c("Cartesian", setdiff(intersect(names(PAL_CHART), unique(d$chart)), "Cartesian"))
  d |> mutate(chart = factor(chart, levels = lv), source = factor(source),
              task = factor(task), calls = as.integer(round(force_calls)))
}

# Seven L-BFGS variants on 12 MLIP relaxations.
prep_rgmin <- function(csv_dir) {
  d <- read_opt(csv_dir, "rgmin_descriptor_relax")
  if (is.null(d)) return(NULL)
  lab <- c(lbfgs_euclidean = "Euclidean L-BFGS", lbfgs_lindh = "Lindh-precon. L-BFGS",
           rlbfgs_rigid = "Rigid-quotient RLBFGS", lbfgs_soap_precon = "SOAP-precon. L-BFGS",
           lbfgs_morse_precon = "Morse-precon. L-BFGS", rlbfgs_soap_manifold = "Riemannian SOAP L-BFGS",
           rlbfgs_morse_manifold = "Riemannian Morse L-BFGS")
  d <- d |> mutate(
    solver_label = ifelse(is.na(lab[solver]), solver, lab[solver]),
    backend_label = ifelse(backend == "uma", "UMA-S-1.1", ifelse(backend == "metatomic", "PET-MAD", backend)),
    task = paste(backend, system, sep = ":"),
    converged = as_bool(converged), success = as.integer(converged), calls = as.integer(evals))
  lv <- c("Euclidean L-BFGS", setdiff(intersect(unname(lab), unique(d$solver_label)), "Euclidean L-BFGS"),
          setdiff(unique(d$solver_label), unname(lab)))
  d |> mutate(solver = factor(solver_label, levels = lv),
              backend = factor(backend_label), task = factor(task))
}

# Tangent and spring variants of the SOAP band.
prep_tangent <- function(csv_dir) {
  d <- read_opt(csv_dir, "descriptor_tangent_ablation")
  if (is.null(d)) return(NULL)
  lab <- c(improved_ew_high = "Improved + EW-high", improved_dneb = "Improved + DNEB",
           improved_ew_low = "Improved + EW-low", improved_uniform = "Improved + uniform",
           simple_ew_high = "Bisector + EW-high", spline_ew_high = "Spline + EW-high")
  d <- d |> mutate(task = system, task_system = system, barrier = barrier_eV,
                   variant_label = ifelse(is.na(lab[variant]), variant, lab[variant]),
                   mlip = mlip_label(system))
  d <- flag_success(d)
  lv <- c("Improved + EW-high", setdiff(intersect(unname(lab), unique(d$variant_label)), "Improved + EW-high"),
          setdiff(unique(d$variant_label), unname(lab)))
  d |> mutate(variant = factor(variant_label, levels = lv), mlip = factor(mlip),
              task = factor(task), calls = as.integer(force_calls))
}

# Three GPRidge arms on the Baker-24 reactions (UMA-S-1.1).
prep_gpridge <- function(csv_dir) {
  d <- read_opt(csv_dir, "gpridge_descriptors_all_uma")
  if (is.null(d)) return(NULL)
  lab <- c(vanilla_pair = "Pairwise", rgdesc_soap_resid = "SOAP residual (SE)",
           rgdesc_soap_matern52 = "SOAP residual (Matern-5/2)")
  d <- d |> mutate(arm_label = ifelse(is.na(lab[arm]), arm, lab[arm]),
                   converged = as_bool(converged), success = as.integer(converged),
                   task = factor(label), calls = as.integer(oracle_calls),
                   wall_s = as.numeric(wall_s), n_atoms = as.numeric(n_atoms))
  d$log_n_c <- log(d$n_atoms) - mean(log(d$n_atoms))
  lv <- c("Pairwise", setdiff(intersect(unname(lab), unique(d$arm_label)), "Pairwise"),
          setdiff(unique(d$arm_label), unname(lab)))
  d |> mutate(arm = factor(arm_label, levels = lv))
}

# Endpoint-rotation sweep (0--180 degrees).
prep_rotation <- function(csv_dir) {
  d <- read_opt(csv_dir, "rotation_invariance_sweep")
  if (is.null(d)) return(NULL)
  lab <- c(cartesian_cineb = "Cartesian", soap_oas = "SOAP", morse_oas = "Morse-pair", ace_oas = "ACE")
  d <- d |> filter(method != "cartesian_kabsch") |>
    mutate(task = paste(system, angle_deg, sep = ":"), task_system = system,
           method_label = ifelse(is.na(lab[method]), method, lab[method]))
  # Reference barrier per reaction, pooled over angles.
  d$converged <- as_bool(d$converged)
  d <- d |> group_by(system) |>
    mutate(ref_barrier = stats::median(barrier[converged], na.rm = TRUE)) |> ungroup()
  si <- suppressWarnings(as.numeric(d$saddle_index))
  d$success <- as.integer(d$converged & (is.na(si) | si == 1) &
                            abs(d$barrier - d$ref_barrier) <= BARRIER_TOL_EV)
  lv <- c("Cartesian", setdiff(unique(d$method_label), "Cartesian"))
  d |> mutate(method = factor(method_label, levels = lv), system = factor(system),
              task = factor(task), calls = as.integer(force_calls))
}

kabsch_counts <- function(csv_dir) {
  out <- list()
  for (nm in c("mlip_neb", "xtb_neb", "neb_comparison", "rotation_invariance_sweep")) {
    d <- read_opt(csv_dir, nm)
    if (is.null(d) || !"method" %in% names(d)) next
    k <- d[d$method == "cartesian_kabsch", ]
    if (nrow(k)) out[[nm]] <- tibble(dataset = nm, n = nrow(k), converged = sum(as_bool(k$converged)))
  }
  bind_rows(out)
}
