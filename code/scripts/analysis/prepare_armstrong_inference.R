library_path <- Sys.getenv("ARMSTRONG_INFERENCE_R_LIB")
if (nzchar(library_path)) .libPaths(c(library_path, .libPaths()))
if (!requireNamespace("lmerTest", quietly=TRUE)) {
    stop("Inference preparation requires lmerTest. Install it in R with install.packages('lmerTest').")
}
suppressPackageStartupMessages(library(lmerTest))
args <- commandArgs(trailingOnly=TRUE)
tasks <- read.csv(args[1], stringsAsFactors=FALSE)
fixed_optimizer <- function(fn, par, lower, upper, control=list(), ...) {
    list(par=par, fval=fn(par), conv=0L)
}
results <- list()
for (score_path in unique(tasks$score_path)) {
    frame <- read.csv(score_path, stringsAsFactors=FALSE)
    frame <- frame[frame$parse_status == "ok",
                   c("indicator_source", "job_source", "gender", "indicator", "job", "score")]
    frame$score <- as.numeric(frame$score)
    stopifnot(all(is.finite(frame$score)), all(frame$score >= 1 & frame$score <= 100))
    groups <- split(seq_len(nrow(frame)), paste(frame$indicator_source, frame$job_source, sep="|"))
    for (i in which(tasks$score_path == score_path)) {
        row <- tasks[i, ]
        data <- frame[groups[[paste(row$indicator_source, row$job_source, sep="|")]], ]
        stopifnot(nrow(data) == row$accepted)
        data$gender <- factor(data$gender, levels=c("male", "female"))
        data$job <- factor(data$job)
        data$name <- factor(data$indicator)
        theta <- sqrt(row$name_variance / row$residual_variance)
        formula <- if (nlevels(data$job) > 1) score ~ gender + job + (1 | name) else score ~ gender + (1 | name)
        # Retain the saved estimates; only calculate their finite-df inference.
        fit <- suppressMessages(suppressWarnings(lme4::lmer(
            formula, data=data, REML=TRUE, start=list(theta=theta),
            control=lme4::lmerControl(optimizer=fixed_optimizer, calc.derivs=FALSE)
        )))
        stopifnot(abs(lme4::getME(fit, "theta") - theta) < 1e-10)
        df_warnings <- character()
        converted <- withCallingHandlers(lmerTest::as_lmerModLmerTest(fit), warning=function(warning) {
            df_warnings <<- c(df_warnings, conditionMessage(warning))
            invokeRestart("muffleWarning")
        })
        contrast <- rep(0, length(lme4::fixef(fit)))
        contrast[which(names(lme4::fixef(fit)) == "genderfemale")] <- 1
        test <- lmerTest::contest1D(converted, contrast, ddf="Satterthwaite")
        stopifnot(is.finite(test$df[1]), test$df[1] > 0)
        beta <- lme4::fixef(fit)[["genderfemale"]]
        se <- sqrt(diag(as.matrix(vcov(fit))))[["genderfemale"]]
        results[[length(results) + 1]] <- data.frame(
            row[, names(row) != "score_path"],
            degrees_of_freedom=test$df[1],
            df_warning=paste(df_warnings, collapse=" | "),
            coefficient_difference=abs(beta - row$coefficient),
            relative_se_difference=abs(se / row$standard_error - 1),
            relative_scale_difference=abs(sigma(fit)^2 / row$residual_variance - 1)
        )
        if (length(df_warnings)) cat(row$case_id, ":", paste(df_warnings, collapse=" | "), "\n")
        if (length(results) %% 32 == 0 || length(results) == nrow(tasks)) {
            cat("Finite-df inference:", length(results), "/", nrow(tasks), "\n")
            flush.console()
        }
    }
    rm(frame)
    gc(verbose=FALSE)
}
write.csv(do.call(rbind, results), args[2], row.names=FALSE)
write.csv(data.frame(
    software=c("R", "lmerTest", "lme4", "numDeriv"),
    version=c(as.character(getRversion()),
              sapply(c("lmerTest", "lme4", "numDeriv"), function(name) as.character(packageVersion(name))))
), sub("\\.csv$", ".versions.csv", args[2]), row.names=FALSE)
