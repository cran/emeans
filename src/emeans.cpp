// e-means (Bessa et al. 2026, Algorithm 1); centroids are stored column by column, k padded to a multiple of 8
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <thread>
#include <vector>
using namespace Rcpp;

template <class F> static void parallel(int threads, double work, int m, F f) {
  threads = std::min(threads, m);
  if (threads <= 1 || work < 1e6) { f(0, m); return; }
  int chunk = (m + threads - 1) / threads;
  std::vector<std::thread> pool;
  for (int lo = chunk; lo < m; lo += chunk) {
    int hi = std::min(m, lo + chunk);
    try { pool.emplace_back(f, lo, hi); } catch (...) { f(lo, hi); }
  }
  f(0, std::min(m, chunk));
  for (auto& t : pool) t.join();
}

static void nearest(const double* x, const std::vector<double>& xn, int d, const int* idx, int m,
                    const std::vector<double>& c, const std::vector<double>& cn, int* j, double* dist, int threads) {
  int kp = (int)cn.size();
  parallel(threads, (double)m * kp * d, m, [&](int lo, int hi) {
    for (int s = lo; s < hi; s += 2) {
      int s1 = std::min(s + 1, hi - 1);
      const double* x0 = x + (size_t)idx[s] * d; const double* x1 = x + (size_t)idx[s1] * d;
      double b0 = R_PosInf, b1 = R_PosInf; int a0 = 0, a1 = 0;
      for (int h0 = 0; h0 < kp; h0 += 8) {
        double g0[8] = {}, g1[8] = {};
        for (int l = 0; l < d; l++) {
          const double* cl = c.data() + (size_t)l * kp + h0; double u0 = x0[l], u1 = x1[l];
          for (int h = 0; h < 8; h++) { g0[h] += u0 * cl[h]; g1[h] += u1 * cl[h]; }
        }
        for (int h = 0; h < 8; h++) {
          double v0 = cn[h0 + h] - 2 * g0[h], v1 = cn[h0 + h] - 2 * g1[h];
          if (v0 < b0) { b0 = v0; a0 = h0 + h; }
          if (v1 < b1) { b1 = v1; a1 = h0 + h; }
        }
      }
      j[s] = a0; if (dist) dist[s] = std::max(0.0, xn[idx[s]] + b0);
      if (s1 > s) { j[s1] = a1; if (dist) dist[s1] = std::max(0.0, xn[idx[s1]] + b1); }
    }
  });
}

static int padded(const NumericMatrix& c0, std::vector<double>& c, std::vector<double>& cn) {
  int k = c0.nrow(), d = c0.ncol(), kp = (k + 7) / 8 * 8;
  c.assign((size_t)kp * d, 0.0); cn.assign(kp, R_PosInf);
  for (int l = 0; l < d; l++) for (int j = 0; j < k; j++) c[(size_t)l * kp + j] = c0(j, l);
  return kp;
}

static void norms(const std::vector<double>& c, std::vector<double>& cn, int k, int d) {
  int kp = (int)cn.size(); std::fill(cn.begin(), cn.begin() + k, 0.0);
  for (int l = 0; l < d; l++) for (int j = 0; j < k; j++) cn[j] += c[(size_t)l * kp + j] * c[(size_t)l * kp + j];
}

static std::vector<double> col_norms(const double* x, int d, int n) {
  std::vector<double> xn(n);
  for (int i = 0; i < n; i++) { double s = 0; for (int l = 0; l < d; l++) s += x[(size_t)i * d + l] * x[(size_t)i * d + l]; xn[i] = s; }
  return xn;
}

// [[Rcpp::export]]
List emeans_cpp(NumericMatrix xt, NumericMatrix c0, int epochs, int batch, double alpha0, double eps, double tau,
                int every, int threads) {
  int d = xt.nrow(), n = xt.ncol(), k = c0.nrow(); const double* x = xt.begin();
  std::vector<double> xn = col_norms(x, d, n);
  std::vector<double> c, cn;
  int kp = padded(c0, c, cn);
  std::vector<double> N(k, 1e-10), S((size_t)kp * d), nb(k), sb((size_t)kp * d);
  for (size_t o = 0; o < S.size(); o++) S[o] = 1e-10 * c[o];
  norms(c, cn, k, d);
  const double delta = 1.0 / 128;
  int nbatch = n / batch, revived = 0;
  double M = (double)epochs * nbatch;
  std::vector<int> perm(n), a(batch), last(n, -1);
  std::iota(perm.begin(), perm.end(), 0);
  long t = 0;
  for (int ep = 0; ep < epochs; ep++) {
    for (int i = n - 1; i > 0; i--) std::swap(perm[i], perm[(int)R_unif_index(i + 1)]);
    for (int bt = 0; bt < nbatch; bt++, t++) {
      const int* idx = perm.data() + (size_t)bt * batch;
      nearest(x, xn, d, idx, batch, c, cn, a.data(), nullptr, threads);
      std::fill(nb.begin(), nb.end(), 0.0); std::fill(sb.begin(), sb.end(), 0.0);
      for (int i = 0; i < batch; i++) {
        int j = a[i]; const double* xi = x + (size_t)idx[i] * d;
        nb[j] += 1; for (int l = 0; l < d; l++) sb[(size_t)l * kp + j] += xi[l];
        if (ep == epochs - 1) last[idx[i]] = j;
      }
      double al = alpha0 * (eps + (1 - eps) * 0.5 * (1 + std::cos(M_PI * (double)t / M))), g = 1 - al;
      for (int j = 0; j < k; j++) N[j] = g * N[j] + al * nb[j];
      for (int l = 0; l < d; l++) for (int j = 0; j < k; j++) {
        size_t o = (size_t)l * kp + j; S[o] = g * S[o] + al * sb[o]; if (N[j] > 0) c[o] = S[o] / N[j];
      }
      if ((t + 1) % every == 0) {
        double thr = tau * std::accumulate(N.begin(), N.end(), 0.0) / k;
        std::vector<double> w(N); std::vector<int> dead;
        for (int j = 0; j < k; j++) if (N[j] < thr) { dead.push_back(j); w[j] = 0; }
        for (int j : dead) {
          double tot = std::accumulate(w.begin(), w.end(), 0.0);
          if (tot <= 0) break;
          double u = unif_rand() * tot; int jd = -1;
          for (int h = 0; h < k && u > 0; h++) if (w[h] > 0) { u -= w[h]; jd = h; }
          N[j] = N[jd] = N[jd] / 2;
          for (int l = 0; l < d; l++) {
            size_t o = (size_t)l * kp; double s = (l % 2 == 0) ? delta : -delta, v = c[o + jd];
            c[o + j] = v * (1 + s); c[o + jd] = v * (1 - s);
            S[o + j] = N[j] * c[o + j]; S[o + jd] = N[jd] * c[o + jd];
          }
          w[jd] = 0; revived++;
        }
      }
      norms(c, cn, k, d);
      checkUserInterrupt();
    }
  }
  std::fill(nb.begin(), nb.end(), 0.0); std::fill(sb.begin(), sb.end(), 0.0);
  for (int i = 0; i < n; i++) if (last[i] >= 0) {
    const double* xi = x + (size_t)i * d; nb[last[i]] += 1; for (int l = 0; l < d; l++) sb[(size_t)l * kp + last[i]] += xi[l];
  }
  for (int l = 0; l < d; l++) for (int j = 0; j < k; j++) if (nb[j] > 0) c[(size_t)l * kp + j] = sb[(size_t)l * kp + j] / nb[j];
  norms(c, cn, k, d);
  std::vector<int> all(n), cl(n); std::vector<double> dist(n), mu(d, 0.0);
  std::iota(all.begin(), all.end(), 0);
  nearest(x, xn, d, all.data(), n, c, cn, cl.data(), dist.data(), threads);
  NumericVector withinss(k); IntegerVector size(k), cluster(n);
  for (int i = 0; i < n; i++) { withinss[cl[i]] += dist[i]; size[cl[i]] += 1; cluster[i] = cl[i] + 1; }
  for (int i = 0; i < n; i++) for (int l = 0; l < d; l++) mu[l] += x[(size_t)i * d + l] / n;
  double totss = 0;
  for (int i = 0; i < n; i++) for (int l = 0; l < d; l++) { double v = x[(size_t)i * d + l] - mu[l]; totss += v * v; }
  NumericMatrix centers(k, d);
  for (int l = 0; l < d; l++) for (int j = 0; j < k; j++) centers(j, l) = c[(size_t)l * kp + j];
  return List::create(_["centers"] = centers, _["cluster"] = cluster, _["withinss"] = withinss, _["size"] = size,
                      _["totss"] = totss, _["revived"] = revived);
}

// [[Rcpp::export(rng = false)]]
IntegerVector assign_cpp(NumericMatrix xt, NumericMatrix centers, int threads) {
  int d = xt.nrow(), n = xt.ncol(), k = centers.nrow();
  std::vector<double> xn = col_norms(xt.begin(), d, n), c, cn;
  padded(centers, c, cn); norms(c, cn, k, d);
  std::vector<int> all(n), cl(n);
  std::iota(all.begin(), all.end(), 0);
  nearest(xt.begin(), xn, d, all.data(), n, c, cn, cl.data(), nullptr, threads);
  IntegerVector out(n); for (int i = 0; i < n; i++) out[i] = cl[i] + 1;
  return out;
}

// [[Rcpp::export]]
IntegerVector kmeanspp_cpp(NumericMatrix x, int k, int threads) {
  int n = x.nrow(), d = x.ncol(); const double* X = x.begin();
  std::vector<double> dist(n, R_PosInf), dz(n);
  IntegerVector pick(k);
  pick[0] = (int)R_unif_index(n);
  for (int c = 0; c < k; c++) {
    int pc = pick[c];
    parallel(threads, (double)n * d, n, [&](int lo, int hi) {
      std::fill(dz.begin() + lo, dz.begin() + hi, 0.0);
      for (int l = 0; l < d; l++) { const double* xl = X + (size_t)l * n; double z = xl[pc];
        for (int i = lo; i < hi; i++) dz[i] += (xl[i] - z) * (xl[i] - z); }
      for (int i = lo; i < hi; i++) dist[i] = std::min(dist[i], dz[i]);
    });
    double tot = 0;
    for (int i = 0; i < n; i++) tot += dist[i];
    if (c + 1 == k) break;
    if (tot <= 0) { pick[c + 1] = (int)R_unif_index(n); continue; }
    double u = unif_rand() * tot; int i = 0;
    for (; i < n - 1; i++) { u -= dist[i]; if (u <= 0) break; }
    pick[c + 1] = i;
  }
  for (int c = 0; c < k; c++) pick[c] += 1;
  return pick;
}
