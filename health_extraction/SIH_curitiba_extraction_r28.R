# =====================================================================================================================
# SIH_curitiba_extraction_r28.R
# Hospital admissions of Curitiba residents, 1 August 2023 to 31 July 2024, from the SIH/SUS reduced AIH files (DATASUS, n.d.)
# read with the microdatasus R package (Saldanha et al., 2019). This script produced the monthly asthma counts of the manuscript
# (extraction of 2 December 2026: 597 admissions, J45 589 and J46 8; none with J30 or J30.1).
#
# Rules
#   1. Codes. Exact ICD-10 codes on the principal diagnosis (DIAG_PRINC), matched on 3 or 4 characters (World Health Organization, 2016).
#   2. One count per admission. Only normal AIHs are kept (IDENT == "1"; 3 = continuation, 5 = long stay) and each AIH number (N_AIH)
#      is counted once, on its earliest processing month (Ministerio da Saude, 2017; Cerqueira et al., 2019).
#   3. Coverage. RD files are published by the state of the HOSPITAL and by PROCESSING month, not by admission date, and a rejected
#      bill may be presented again up to the sixth month after discharge (Ministerio da Saude, 2017). The script reads every state, so
#      that residents admitted elsewhere are counted, and the processing months August 2023 to PROC_END, with a table that shows when the
#      count of the study window stops changing (it did not change after the files of September 2024).
#   4. Nothing is overwritten. Each run writes into a new folder named after the extraction date and stops if that folder exists.
#   5. Personal data (LGPD, Law 13.709/2018, Art. 13). Postcode (CEP) and birth date (NASC) are never kept. The only row-level file
#      (minimal fields) goes to RESTRICTED_DIR and stays inside the institution. Every shareable output is an aggregate.
#   6. Downloads run state by state; each file is retried after a pause and cached, and a rerun fetches only what is missing.
#
# Outcomes (exact ICD-10 codes on DIAG_PRINC, written without the dot, e.g. "J459")
#   asthma_J45_J46        J45 or J46                     primary outcome
#   asthma_J45            J45
#   allergic_rhinitis_J30 J30                            secondary outcome
#   pollen_rhinitis_J301  J30.1 (allergic rhinitis due to pollen)
#
# Needs: R >= 4.1, microdatasus 3.0.0 (fetch_datasus with vars, stop_on_error, timeout), dplyr, readr, lubridate,
#        tidyr, jsonlite, tools. Download size with all 27 states: several GB.
# Run:   Rscript SIH_curitiba_extraction_r28.R      (or source() it in RStudio). Re-running resumes from the cached months.
# =====================================================================================================================

suppressPackageStartupMessages({
  library(dplyr); library(readr); library(lubridate); library(tidyr); library(jsonlite)
})

# ------------------------------------------------------------------ parameters (every choice is written to the manifest)
WIN_START      <- as.Date("2023-08-01")   # study window: the 2023-2024 Hirst campaign
WIN_END        <- as.Date("2024-07-31")
PROC_START     <- as.Date("2023-08-01")   # first processing month read (an admission cannot be processed before it happens)
PROC_END       <- as.Date("2025-12-01")   # last processing month read; extend it if the stability table still moves
UFS            <- c("AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA",
                    "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO")   # all 27 states
TRIES          <- 4                       # attempts per file, on top of the two retries microdatasus makes itself
PAUSE_S        <- 20                      # pause before attempt k after a NETWORK error: k * PAUSE_S seconds
MUNIC_RES_CWB  <- "410690"                # Curitiba, 6-digit IBGE code used by SIH for the municipality of residence
POP_2022       <- 1773718                 # Curitiba, 2022 Census (IBGE, 2022), as in the manuscript
VARS           <- c("N_AIH", "IDENT", "DT_INTER", "DT_SAIDA", "MUNIC_RES", "MUNIC_MOV", "DIAG_PRINC", "ANO_CMPT", "MES_CMPT")
EXTRACTION_DAY <- format(Sys.Date(), "%Y-%m-%d")
OUT_DIR        <- file.path("sih_outputs", paste0("extraction_", EXTRACTION_DAY))       # aggregates: shareable
RESTRICTED_DIR <- file.path("sih_restricted", paste0("extraction_", EXTRACTION_DAY))    # row-level: keep inside UFPR
CACHE_DIR      <- file.path("sih_restricted", "cache_by_processing_month")              # one RDS per processing month

if (file.exists(file.path(OUT_DIR, "sih_extraction_manifest.json")))
  stop("Output folder ", OUT_DIR, " holds a finished run. Nothing is overwritten: rename it first.")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE); dir.create(RESTRICTED_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(CACHE_DIR, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------ 0. R's temporary folder (where microdatasus writes each .dbc)
fresh_tempdir <- function() {
  td <- tempdir(check = TRUE)                                  # recreates the folder (new name) if Windows removed it
  writeLines("keeps this folder non-empty during the run", file.path(td, "keep_tempdir.txt"))
  probe <- file.path(td, "probe.dbc.part.curltmp")
  ok <- tryCatch({ writeLines("x", probe); file.exists(probe) }, error = function(e) FALSE, warning = function(w) FALSE); unlink(probe)
  if (!ok) stop("R cannot write to its temporary folder ", td, ". Restart R (Session > Restart R) and run again. If it persists, ",
                "check whether antivirus or 'Controlled folder access' blocks R from writing in AppData\\Local\\Temp.")
  td
}
is_local_error <- function(e) grepl("Failed to open file|cannot open file|No such file or directory|Permission denied", conditionMessage(e))
message("temporary folder: ", fresh_tempdir())

# ------------------------------------------------------------------ 1. download, one state and one processing month at a time
# Each file is filtered to Curitiba residents as soon as it is read, so memory stays small. A file that still fails after TRIES
# attempts is listed, not skipped silently: the run stops after the loop and names it, and a rerun fetches only the missing files.
fetch_uf_month <- function(uf, d) {
  f <- file.path(CACHE_DIR, sprintf("RD%s_%s_cwb.rds", uf, format(d, "%Y-%m")))
  if (file.exists(f)) return(readRDS(f))
  x <- NULL
  for (k in seq_len(TRIES)) {
    fresh_tempdir()
    x <- tryCatch(microdatasus::fetch_datasus(year_start = year(d), month_start = month(d), year_end = year(d), month_end = month(d),
                                              uf = uf, information_system = "SIH-RD", vars = VARS,
                                              stop_on_error = TRUE, timeout = 600),
                  error = function(e) e)
    if (!inherits(x, "error")) break
    local <- is_local_error(x)
    message(sprintf("  %s %s: attempt %d of %d failed, %s error (%s)", uf, format(d, "%Y-%m"), k, TRIES,
                    if (local) "LOCAL" else "network", gsub("\\s+", " ", conditionMessage(x))))
    if (local && k >= 2) break                                 # a fresh temporary folder did not help: no point in waiting
    if (k < TRIES && !local) Sys.sleep(k * PAUSE_S)
  }
  if (inherits(x, "error")) { LAST_ERROR <<- x; return(NULL) }
  miss <- setdiff(VARS, names(x))
  if (length(miss)) stop("Columns missing in RD", uf, format(d, "%y%m"), ".dbc: ", paste(miss, collapse = ", "))
  x <- x %>% mutate(across(everything(), as.character)) %>% filter(trimws(MUNIC_RES) == MUNIC_RES_CWB) %>% mutate(uf_hospital = uf)
  saveRDS(x, f)
  x
}

# ------------------------------------------------------------------ 2. cleaning rules (a function, so they can be tested)
classify <- function(raw) {
  raw %>%
    mutate(N_AIH = trimws(N_AIH), IDENT = trimws(IDENT), MUNIC_RES = trimws(MUNIC_RES),
           DIAG_PRINC = toupper(gsub("[^A-Za-z0-9]", "", DIAG_PRINC)),
           icd3 = substr(DIAG_PRINC, 1, 3), icd4 = substr(DIAG_PRINC, 1, 4),
           dt_inter = suppressWarnings(as.Date(ymd(DT_INTER))),
           cmpt = as.Date(sprintf("%s-%02d-01", ANO_CMPT, as.integer(MES_CMPT))),
           asthma_J45_J46        = icd3 %in% c("J45", "J46"),
           asthma_J45            = icd3 == "J45",
           allergic_rhinitis_J30 = icd3 == "J30",
           pollen_rhinitis_J301  = icd4 == "J301")
}
GROUPS <- c("asthma_J45_J46", "asthma_J45", "allergic_rhinitis_J30", "pollen_rhinitis_J301")

select_admissions <- function(x) {
  # normal AIHs of residents, one row per AIH number (the earliest processing month if an AIH appears twice)
  x %>% filter(MUNIC_RES == MUNIC_RES_CWB, IDENT == "1") %>%
    arrange(N_AIH, cmpt) %>% distinct(N_AIH, .keep_all = TRUE)
}

garwood <- function(n, level = 0.95) {     # exact Poisson interval of a count (Garwood, 1936)
  a <- (1 - level) / 2
  data.frame(lo = ifelse(n == 0, 0, qchisq(a, 2 * n) / 2), hi = qchisq(1 - a, 2 * (n + 1)) / 2)
}

run_extraction <- function(raw) {
  x <- classify(raw)
  steps <- tibble(step = character(), rows = integer())
  add <- function(s, d) steps <<- bind_rows(steps, tibble(step = s, rows = nrow(d)))
  add("rows of Curitiba residents in the files read", x)
  bad_date <- sum(is.na(x$dt_inter)); if (bad_date) warning(bad_date, " rows with an unreadable DT_INTER were dropped")
  x <- x %>% filter(!is.na(dt_inter))
  add("readable admission date", x)
  x1 <- x %>% filter(IDENT == "1");                  add("normal AIH (IDENT == 1)", x1)
  adm <- select_admissions(x);                        add("one row per N_AIH", adm)
  adm_w <- adm %>% filter(dt_inter >= WIN_START, dt_inter <= WIN_END)
  add("admission date in the study window", adm_w)
  for (g in GROUPS) add(paste0("window, ", g), adm_w[adm_w[[g]], ])
  list(x = x, adm = adm, adm_w = adm_w, steps = steps)
}

# ------------------------------------------------------------------ 3. run (skipped when the file is sourced by the test)
if (!exists("SIH_TEST_MODE")) {
  months <- seq(PROC_START, PROC_END, by = "month")
  got <- list(); missing <- character(); run_of_failures <- 0; LAST_ERROR <- NULL
  for (d in as.list(months)) {
    message("processing month ", format(d, "%Y-%m"))
    for (uf in UFS) {
      x <- fetch_uf_month(uf, d)
      if (is.null(x)) {
        missing <- c(missing, sprintf("RD%s%s.dbc", uf, format(d, "%y%m"))); run_of_failures <- run_of_failures + 1
        if (run_of_failures >= 3) {  # three different files in a row: the computer or the connection, not one file
          why <- if (is_local_error(LAST_ERROR))
            paste0("The error is LOCAL: the downloaded file could not be written in R's temporary folder (", tempdir(), "). ",
                   "Restart R (Session > Restart R) and run again. If it persists, antivirus or Windows 'Controlled folder access' ",
                   "is blocking R from writing in AppData\\Local\\Temp.")
          else "The error is in the NETWORK: the DataSUS server is down or blocked from this computer. Try again later or from another network."
          stop("Three files in a row failed (", paste(tail(missing, 3), collapse = ", "), "). ", why,
               " Last message: ", gsub("\\s+", " ", conditionMessage(LAST_ERROR)), ". Files already cached are kept.")
        }
      } else {
        got[[length(got) + 1]] <- x; run_of_failures <- 0
      }
    }
  }
  if (length(missing)) {
    writeLines(missing, file.path(OUT_DIR, "MISSING_files_rerun_to_fetch.txt"))
    stop(length(missing), " file(s) could not be downloaded: ", paste(missing, collapse = ", "),
         ". Everything else is cached; run the script again to fetch only these.")
  }
  unlink(file.path(OUT_DIR, "MISSING_files_rerun_to_fetch.txt"))   # left by an incomplete run
  raw <- bind_rows(got)
  r <- run_extraction(raw)

  # stability: admissions of the window counted with the files up to each processing month
  stab <- lapply(months, function(m) {
    a <- select_admissions(r$x %>% filter(cmpt <= m)) %>% filter(dt_inter >= WIN_START, dt_inter <= WIN_END)
    tibble(last_processing_month = format(m, "%Y-%m"), !!!setNames(lapply(GROUPS, function(g) sum(a[[g]])), GROUPS))
  }) %>% bind_rows()

  # hospital state of the admissions in the window (what a Parana-only extraction misses)
  by_uf <- r$adm_w %>% count(uf_hospital, name = "admissions_all_codes") %>%
    left_join(r$adm_w %>% filter(asthma_J45_J46) %>% count(uf_hospital, name = "asthma_J45_J46"), by = "uf_hospital")

  # daily and monthly counts (aggregates), with rates per 100,000 and exact intervals
  long <- r$adm_w %>% select(dt_inter, all_of(GROUPS)) %>% pivot_longer(-dt_inter, names_to = "group", values_to = "hit") %>%
    filter(hit)
  daily <- long %>% count(date = dt_inter, group, name = "n") %>%
    complete(date = seq(WIN_START, WIN_END, by = "day"), group = GROUPS, fill = list(n = 0L)) %>% arrange(group, date)
  monthly <- daily %>% mutate(month = floor_date(date, "month")) %>% group_by(group, month) %>%
    summarise(n = sum(n), .groups = "drop") %>%
    mutate(rate_per_100k = 1e5 * n / POP_2022) %>% bind_cols(garwood(.$n)) %>%
    mutate(rate_lo = 1e5 * lo / POP_2022, rate_hi = 1e5 * hi / POP_2022) %>% select(-lo, -hi)

  write_csv(r$steps, file.path(OUT_DIR, "sih_cwb_filter_steps.csv"))
  write_csv(stab,    file.path(OUT_DIR, "sih_cwb_stability_by_processing_month.csv"))
  write_csv(by_uf,   file.path(OUT_DIR, "sih_cwb_hospital_state.csv"))
  write_csv(daily,   file.path(OUT_DIR, "sih_cwb_daily_counts_2023-08_2024-07.csv"))
  write_csv(monthly, file.path(OUT_DIR, "sih_cwb_monthly_counts_2023-08_2024-07.csv"))

  rows_file <- file.path(RESTRICTED_DIR, "RESTRICTED_sih_cwb_admissions_rows.rds")    # no CEP, no birth date
  saveRDS(r$adm_w %>% select(N_AIH, dt_inter, DT_SAIDA, MUNIC_MOV, uf_hospital, cmpt, DIAG_PRINC, all_of(GROUPS)), rows_file)

  manifest <- list(
    extraction_day = EXTRACTION_DAY, extraction_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    r_version = R.version.string, microdatasus = as.character(packageVersion("microdatasus")),
    window = c(as.character(WIN_START), as.character(WIN_END)),
    processing_months = c(format(PROC_START, "%Y-%m"), format(PROC_END, "%Y-%m")), ufs = UFS, tries_per_file = TRIES,
    munic_res = MUNIC_RES_CWB, population_2022 = POP_2022, vars = VARS,
    rules = c("IDENT == 1", "one row per N_AIH (earliest processing month)", "exact ICD-10 codes on DIAG_PRINC"),
    restricted_rows_md5 = unname(tools::md5sum(rows_file)),
    outputs = list.files(OUT_DIR))
  write_json(manifest, file.path(OUT_DIR, "sih_extraction_manifest.json"), auto_unbox = TRUE, pretty = TRUE)

  print(r$steps, n = 50); print(tail(stab, 6)); print(by_uf)
  message("Aggregates in ", OUT_DIR, ". Row-level file in ", RESTRICTED_DIR, ": keep it inside the institution.")
}
