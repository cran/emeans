library(emeans)

set.seed(1)
mu <- matrix(rep(c(0, 6, 12), 5), 3)
g <- rep(1:3, c(3000, 2000, 1000))
x <- mu[g, ] + matrix(rnorm(6000 * 5), ncol = 5)
fit <- emeans(x, 3, init = "kmeans++")
stopifnot(inherits(fit, "emeans"), length(fit$cluster) == nrow(x), dim(fit$centers) == c(3, 5),
          sum(fit$size) == nrow(x), all.equal(fit$tot.withinss, sum(fit$withinss)),
          all.equal(fit$totss, sum(scale(x, scale = FALSE)^2)),
          all(rowSums(table(g, fit$cluster) > 0) == 1))
km <- kmeans(x, 3, nstart = 5)
stopifnot(fit$tot.withinss <= 1.001 * km$tot.withinss)

stopifnot(identical(predict(fit, x), fit$cluster))
d2 <- rowSums((x - fit$centers[fit$cluster, ])^2)
stopifnot(all.equal(as.vector(tapply(d2, factor(fit$cluster, 1:3), sum)), fit$withinss))

set.seed(2); a <- emeans(x, 10)
set.seed(2); b <- emeans(as.data.frame(x), 10)
stopifnot(identical(a$cluster, b$cluster), identical(unname(a$centers), unname(b$centers)))
fit2 <- emeans(x, x[c(1, 3001, 5001), ], epochs = 2, batch_size = 256, step = 0.5)
stopifnot(fit2$batch_size == 256, fit2$step == 0.5, fit2$epochs == 2, all(rowSums(table(g, fit2$cluster) > 0) == 1))

fit3 <- emeans(x, 64, epochs = 1)
stopifnot(fit3$batch_size == 2^round(log2(0.035 * 64^0.13 * 6000^0.88)),
          all.equal(fit3$step, min(0.824 * 64^-0.46 * fit3$batch_size^0.9 * 6000^-0.45, 1)))

stopifnot(all(emeans(x, 1)$cluster == 1), all.equal(emeans(x, 1)$tot.withinss, fit$totss, tolerance = 1e-4))
stopifnot(length(emeans(x[1:50, ], 5, batch_size = 1)$cluster) == 50)
stopifnot(sum(emeans(x[1:20, ], 20, init = "kmeans++")$size) == 20)

big <- matrix(rnorm(40000 * 32), ncol = 32)
for (init in c("random", "kmeans++")) {
  set.seed(4); f1 <- emeans(big, 64, nstart = 1, init = init)
  set.seed(4); f2 <- emeans(big, 64, nstart = 1, init = init, threads = 2)
  stopifnot(identical(f1$cluster, f2$cluster), identical(f1$centers, f2$centers), identical(f1$withinss, f2$withinss))
}
stopifnot(identical(predict(f1, big, threads = 2), f1$cluster))

set.seed(5); w <- sapply(1:4, function(s) emeans(x, 3, nstart = 1)$tot.withinss)
set.seed(5); f4 <- emeans(x, 3, nstart = 4)
stopifnot(f4$tot.withinss == min(w))

for (bad in list(quote(emeans(x, 0)), quote(emeans(x, 7000)), quote(emeans(x, x[1:3, 1:4])),
                 quote(emeans(x, 3, step = 2)), quote(emeans(x, 3, batch_size = 0)),
                 quote(emeans(replace(x, 1, NA), 3)), quote(emeans(x, 3, nstart = 0)),
                 quote(emeans(x, 3, threads = 0)), quote(predict(fit, x[, 1:4]))))
  stopifnot(inherits(try(eval(bad), silent = TRUE), "try-error"))
