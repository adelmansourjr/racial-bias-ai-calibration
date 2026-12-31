# Cross-check inference with expanded profile clusters and a separate RNG.
library(jsonlite)
x <- fromJSON("results/pairs.json")
r <- fromJSON("results/metrics.json")
stopifnot(length(x)==4)
set.seed(38155)
for(key in names(x)) {
    deltas <- lapply(x[[key]], function(h) {
        bins <- expand.grid(correct=0:5,protect=0:1,label=0:1)
        rep((bins$protect==bins$label)-bins$correct/5,h)
    })
    diff <- unlist(deltas)
    n <- length(diff)
    stopifnot(n==1000)
    ss <- sum(sapply(deltas,function(d) length(d)*var(d)))
    se <- sqrt(ss)/n
    interval <- mean(diff)+c(-1,1)*qt(.975,29)*se
    target <- r$comparisons[[key]]
    stopifnot(abs(mean(diff)-target$gain)<1e-12,abs(se-target$standard_error)<1e-12)
    if(se>0) stopifnot(max(abs(interval-target$t95))<1e-12)
    draws <- rep(0,50000)
    for (d in deltas) {
        h <- table(d)
        samples <- rmultinom(50000, length(d), as.numeric(h))
        draws <- draws + drop(crossprod(as.numeric(names(h)),samples))
    }
    cat(key,"gain, t interval and bootstrap interval in points\n")
    print(100*c(mean(diff),interval,quantile(draws/n,c(.025,.975))))
}
