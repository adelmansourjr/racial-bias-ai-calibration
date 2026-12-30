#!/usr/bin/env Rscript
# Independent base R replay of the paired comparison from the public counts.
script <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script) != 1L) stop("Run this file with Rscript.")
# Rscript encodes spaces in the --file argument on some platforms.
script <- gsub("~+~", " ", sub("^--file=", "", script), fixed = TRUE)
here <- dirname(normalizePath(script, mustWork = TRUE))
path <- file.path(here, "results", "paired.csv")
fields <- c("label", "protected", "native_correct", "count")
x <- read.csv(path, colClasses = "character", check.names = FALSE,
              row.names = NULL, fill = FALSE)
if (!identical(names(x), fields) || nrow(x) != 24L ||
    !all(grepl("^[0-9]+$", unlist(x)))) {
    stop("Expected 24 rows of nonnegative integers in ", paste(fields, collapse = ", "))
}
x[] <- lapply(x, as.numeric)
n <- sum(x$count)
if (n != 825 || any(x$label > 1 | x$protected > 1 | x$native_correct > 5) ||
    anyDuplicated(x[1:3]) > 0L) {
    stop("Expected each binary label/prediction and native count 0..5 once, totalling 825 CVs.")
}

# Each CV has one protected prediction and five paired native answers.
x$fifths <- 5 * (x$protected == x$label) - x$native_correct
cv <- rep(x$fifths, x$count) / 5
if (length(unique(cv)) > 1L) {
    test <- t.test(cv, mu = 0, alternative = "two.sided", conf.level = 0.95)
    student <- test$conf.int
    p <- test$p.value
} else {
    student <- c(NA_real_, NA_real_)
    p <- NA_real_  # The paired t statistic is undefined at zero variance.
}

# Collapse equal differences within each label before sampling whole CVs.
h <- aggregate(count ~ label + fifths, data = x, FUN = sum)
h <- h[h$count > 0, ]
if (length(unique(h$label)) != 2L) stop("Balanced gain requires both reference classes.")
set.seed(810228L, kind = "Mersenne-Twister")
draws <- rmultinom(50000L, size = n, prob = h$count)
raw <- drop(crossprod(h$fifths, draws)) / (5 * n)
class_gain <- function(label, counts) {
    rows <- h$label == label
    weights <- counts[rows, , drop = FALSE]
    drop(crossprod(h$fifths[rows], weights)) / (5 * colSums(weights))
}
balanced_gain <- function(counts) {
    (class_gain(0, counts) + class_gain(1, counts)) / 2
}
balanced <- balanced_gain(draws)
percentile <- function(v) quantile(v, c(0.025, 0.975), type = 7, names = FALSE)
interval <- function(v) sprintf("[%.8f, %.8f] pp", 100 * v[1], 100 * v[2])

cat(sprintf("Raw gain (n = %d)  %.8f pp\n", n, 100 * mean(cv)))
cat(sprintf("Paired Student 95%% CI (df = %d)  %s   two-sided p = %.12g\n",
            n - 1L, interval(student), p))
cat(sprintf("Raw gain bootstrap 95%% CI  %s\n", interval(percentile(raw))))
cat(sprintf("Balanced gain  %.8f pp\n", 100 * balanced_gain(as.matrix(h$count))))
if (all(is.finite(balanced))) {
    cat(sprintf("Balanced gain bootstrap 95%% CI  %s\n", interval(percentile(balanced))))
} else {
    cat(sprintf("Balanced gain bootstrap 95%% CI undefined (%d draws missing a class)\n",
                sum(!is.finite(balanced))))
}
