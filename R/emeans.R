#' e-means clustering
#'
#' Mini-batch k-means of Bessa et al. (2026). Each cluster keeps exponential moving averages of its point count and
#' point sum over mini-batches, and its centroid is their ratio. The step follows a cosine schedule, clusters that lose
#' their points are rebuilt by splitting a large cluster, and after the last epoch each centroid is replaced by the mean
#' of the points assigned to it during that epoch.
#'
#' The defaults follow the paper (empirically obtained but not theoretically justified). The batch size is the paper's law
#' \eqn{B = 0.035\, k^{0.13} n^{0.88} T^{0.81}} (the constant divided by 8 when \eqn{n > 2 \times 10^6}), rounded to a
#' power of two and at most \eqn{n}, and the peak step is
#' \eqn{\alpha_0 = \min(0.824\, k^{-0.46} B^{0.90} n^{-0.45} T^{-0.11}, 1)}, where \eqn{T} is the number of epochs. At
#' update \eqn{t} of \eqn{M = T \lfloor n/B \rfloor} the step is
#' \eqn{\alpha_0 (\epsilon + (1 - \epsilon)(1 + \cos(\pi t / M)) / 2)} with \eqn{\epsilon = 0.1}. Every 5 batches,
#' each cluster whose count is below 0.1 times the mean count takes half of a donor cluster, drawn without replacement
#' with probability proportional to its count. 
#'
#'
#' @param x numeric matrix or data frame, one row per point.
#' @param centers the number of clusters \eqn{k}, or a \eqn{k \times d}{k x d} matrix of initial centroids.
#' @param epochs number of passes over the data, \eqn{T}.
#' @param nstart if \code{centers} is a number, the number of starts; the fit with the smallest total within-cluster
#'   sum of squares is returned, as in \code{\link[stats]{kmeans}} (the paper uses one start).
#' @param batch_size mini-batch size \eqn{B}; by default the paper's law (Details).
#' @param step peak step \eqn{\alpha_0} in \eqn{(0, 1]}; by default the paper's law (Details).
#' @param init initial centroids when \code{centers} is a number: \code{"random"}, \eqn{k} distinct rows of \code{x}
#'   (the paper's choice), or \code{"kmeans++"} (Arthur and Vassilvitskii 2007).
#' @param threads number of threads.
#' @return An object of class \code{"emeans"}, a list with the components of \code{\link[stats]{kmeans}}:
#'   \item{cluster}{the cluster of each point under the final centroids.}
#'   \item{centers}{\eqn{k \times d}{k x d} matrix of centroids.}
#'   \item{totss, withinss, tot.withinss, betweenss}{total, per-cluster within, total within and between sums of
#'     squares.}
#'   \item{size}{the number of points in each cluster.}
#'   and \code{epochs}, \code{batch_size}, \code{step} (the values used) and \code{revived} (the number of revivals).
#' @references Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze, M. and Jégou, H. (2026).
#'   e-means: outperforming k-means (in one-tenth the epochs). \doi{10.48550/arXiv.2611.09501}.
#'
#'   Arthur, D. and Vassilvitskii, S. (2007). k-means++: the advantages of careful seeding. \emph{SODA}, 1027--1035.
#' @examples
#' set.seed(1)
#' x <- rbind(matrix(rnorm(2000, 0), ncol = 2), matrix(rnorm(2000, 5), ncol = 2))
#' fit <- emeans(x, 2)
#' fit
#' table(fit$cluster, rep(1:2, each = 1000))
#' predict(fit, matrix(c(0, 0, 5, 5), 2, byrow = TRUE))
#' @export
emeans <- function(x, centers, epochs = 3, nstart = 10L, batch_size = NULL, step = NULL,
                   init = c("random", "kmeans++"), threads = 1) {
  x <- as.matrix(x)
  if (!is.numeric(x) || anyNA(x) || any(!is.finite(x))) stop("'x' must be numeric with finite values")
  storage.mode(x) <- "double"
  n <- nrow(x); d <- ncol(x); init <- match.arg(init)
  nstart <- as.integer(nstart); threads <- as.integer(threads)
  if (nstart < 1L) stop("'nstart' must be at least 1")
  if (threads < 1L) stop("'threads' must be at least 1")
  draw <- length(centers) == 1L
  if (draw) {
    k <- as.integer(centers)
    if (k < 1L || k > n) stop("'centers' must be between 1 and nrow(x)")
  } else {
    centers <- as.matrix(centers); k <- nrow(centers)
    if (ncol(centers) != d) stop("'centers' must have ncol(x) columns")
    storage.mode(centers) <- "double"
    nstart <- 1L
  }
  epochs <- as.integer(epochs)
  if (epochs < 1L) stop("'epochs' must be at least 1")
  if (is.null(batch_size)) {
    a <- if (n > 2e6) 0.035 / 8 else 0.035
    batch_size <- max(1, min(n, 2^round(log2(a * k^0.13 * n^0.88 * epochs^0.81))))
  }
  batch_size <- as.integer(batch_size)
  if (batch_size < 1L || batch_size > n) stop("'batch_size' must be between 1 and nrow(x)")
  if (is.null(step)) step <- min(0.824 * k^-0.46 * batch_size^0.90 * n^-0.45 * epochs^-0.11, 1)
  if (step <= 0 || step > 1) stop("'step' must be in (0, 1]")

  xt <- t(x); r <- NULL
  for (s in seq_len(nstart)) {
    if (draw) centers <- x[if (init == "random") sample.int(n, k) else kmeanspp_cpp(x, k, threads), , drop = FALSE]
    rs <- emeans_cpp(xt, centers, epochs, batch_size, step, eps = 0.1, tau = 0.1, every = 5L, threads = threads)
    if (is.null(r) || sum(rs$withinss) < sum(r$withinss)) r <- rs
  }
  centers <- r$centers; dimnames(centers) <- list(1:k, colnames(x))
  cluster <- r$cluster; names(cluster) <- rownames(x)
  structure(list(cluster = cluster, centers = centers, totss = r$totss, withinss = r$withinss,
                 tot.withinss = sum(r$withinss), betweenss = r$totss - sum(r$withinss), size = r$size,
                 epochs = epochs, batch_size = batch_size, step = step, revived = r$revived), class = "emeans")
}

#' @export
print.emeans <- function(x, ...) {
  cat(sprintf("e-means clustering with %d clusters (%d epochs, batch size %d, peak step %.3g)\n",
              length(x$size), x$epochs, x$batch_size, x$step))
  cat(sprintf("Cluster sizes: min %d, median %g, max %d; %d empty\n",
              min(x$size), stats::median(x$size), max(x$size), sum(x$size == 0)))
  cat(sprintf("Within-cluster sum of squares %.6g (between_SS / total_SS = %.1f %%)\n",
              x$tot.withinss, 100 * x$betweenss / x$totss))
  invisible(x)
}

#' Assign new points to e-means clusters
#'
#' @param object an \code{"emeans"} fit.
#' @param newdata numeric matrix or data frame with the columns of the data used in the fit.
#' @param threads number of threads.
#' @param ... unused.
#' @return Integer vector: the nearest centroid of each row of \code{newdata}.
#' @export
predict.emeans <- function(object, newdata, threads = 1, ...) {
  newdata <- as.matrix(newdata)
  if (ncol(newdata) != ncol(object$centers)) stop("'newdata' must have ", ncol(object$centers), " columns")
  storage.mode(newdata) <- "double"
  cl <- assign_cpp(t(newdata), object$centers, max(1L, as.integer(threads))); names(cl) <- rownames(newdata)
  cl
}

#' @useDynLib emeans, .registration = TRUE
#' @importFrom Rcpp sourceCpp
NULL
