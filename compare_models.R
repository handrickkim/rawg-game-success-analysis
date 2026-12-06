# New follow-up experiment, not historical results.
# Usage: Rscript compare_models.R genre_combinations.csv
# CSV columns: genre_combo,count,n_genres,avg_added (one row per combination).
library(randomForest)
args <- commandArgs(TRUE)
stopifnot(length(args) == 1)
d <- read.csv(args[1], stringsAsFactors = FALSE)
required <- c("genre_combo","count","n_genres","avg_added")
stopifnot(all(required %in% names(d)), !anyDuplicated(d$genre_combo))
d <- d[complete.cases(d[, required]) & d$count >= 5, required]
stopifnot(nrow(d) >= 20, all(is.finite(d$count)), all(is.finite(d$n_genres)),
          all(is.finite(d$avg_added)), all(d$n_genres >= 1), all(d$avg_added >= 0))
d$novelty_score <- log1p(d$n_genres) / d$count
set.seed(42)
idx <- sample(seq_len(nrow(d)), floor(.8 * nrow(d)))
threshold <- mean(d$avg_added[idx])
d$success <- factor(ifelse(d$avg_added >= threshold, "success", "failure"),
                    levels=c("failure","success"))
train <- d[idx, ]; test <- d[-idx, ]
stopifnot(all(table(train$success)>0), all(table(test$success)>0))
evaluate <- function(name, formula) {
  set.seed(42)
  model <- randomForest(formula, data=train, ntree=500)
  p <- predict(model, test, type="prob")[,"success"]
  pred <- p >= .5; y <- test$success == "success"
  tp <- sum(pred & y); fp <- sum(pred & !y); fn <- sum(!pred & y)
  precision <- if (tp+fp) tp/(tp+fp) else 0
  recall <- tp/sum(y)
  auc <- (sum(rank(p)[y])-sum(y)*(sum(y)+1)/2)/(sum(y)*sum(!y))
  data.frame(model=name, accuracy=mean(pred==y), precision=precision,
             recall=recall, f1=if(precision+recall) 2*precision*recall/(precision+recall) else 0,
             roc_auc=auc)
}
results <- rbind(evaluate("leaky_control", success ~ novelty_score + avg_added),
                 evaluate("novelty_only", success ~ novelty_score),
                 evaluate("genre_structure", success ~ novelty_score + n_genres + count))
print(results)
write.csv(results,"comparison_results.csv",row.names=FALSE)
# Snapshot counts and novelty are retrospective; not a prospective launch forecast.
