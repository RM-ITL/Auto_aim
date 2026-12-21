#include "extended_kalman_filter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace utils
{
ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  data["residual_cx"] = 0.0;
  data["residual_cy"] = 0.0;
  data["residual_w"] = 0.0;
  data["residual_h"] = 0.0;
  data["nis"] = 0.0;
  data["nees"] = 0.0;
  data["nis_fail"] = 0.0;
  data["nees_fail"] = 0.0;
  data["recent_nis_failures"] = 0.0;
}

Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  P = F * P * F.transpose() + Q;
  P = 0.5 * (P + P.transpose()).eval();
  x = f(x);
  return x;
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  return update(z, H, R, [&](const Eigen::VectorXd & x) { return H * x; }, z_subtract);
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  Eigen::VectorXd x_prior = x;

  // pre-fit 新息与先验 S（与 auto_aim/full_model.cpp 保持一致，复用同一 LDLT 分解消除 S.inverse() 隐患）
  Eigen::VectorXd innovation = z_subtract(z, h(x));
  Eigen::MatrixXd S = H * P * H.transpose() + R;
  const Eigen::MatrixXd S_sym = 0.5 * (S + S.transpose());
  const Eigen::LDLT<Eigen::MatrixXd> S_ldlt(S_sym);
  const bool s_ok =
    S_sym.allFinite() && S_ldlt.info() == Eigen::Success &&
    S_ldlt.isPositive() && S_ldlt.vectorD().minCoeff() > 1e-12;

  Eigen::MatrixXd K;
  double nis = std::numeric_limits<double>::quiet_NaN();
  if (s_ok) {
    K = S_ldlt.solve(H * P).transpose();
    nis = innovation.transpose() * S_ldlt.solve(innovation);
  } else {
    const Eigen::MatrixXd S_reg =
      S_sym + 1e-9 * Eigen::MatrixXd::Identity(S_sym.rows(), S_sym.cols());
    const Eigen::LDLT<Eigen::MatrixXd> S_reg_ldlt(S_reg);
    K = S_reg_ldlt.solve(H * P).transpose();
  }

  // Stable Compution of the Posterior Covariance
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  P = (I - K * H) * P * (I - K * H).transpose() + K * R * K.transpose();
  P = 0.5 * (P + P.transpose()).eval();

  x = x_add(x, K * innovation);

  /// 卡方检验（pre-fit 口径 + 动态维数 95% 上分位 + 奇异 P 保护）
  const Eigen::VectorXd dx = x - x_prior;
  const Eigen::MatrixXd P_reg = 0.5 * (P + P.transpose()) + 1e-12 * I;
  const Eigen::LDLT<Eigen::MatrixXd> P_ldlt(P_reg);
  const bool p_ok =
    P_reg.allFinite() && P_ldlt.info() == Eigen::Success &&
    P_ldlt.isPositive() && P_ldlt.vectorD().minCoeff() > 0.0;
  double nees = p_ok ? static_cast<double>(dx.transpose() * P_ldlt.solve(dx))
                     : std::numeric_limits<double>::quiet_NaN();

  auto chi2_95 = [](int dof) -> double {
    if (dof == 4) return 9.488;
    if (dof == 8) return 15.507;
    if (dof == 9) return 16.919;
    if (dof <= 0) return 9.488;
    const double d = static_cast<double>(dof);
    const double term = 1.0 - 2.0 / (9.0 * d) + 1.6448536 * std::sqrt(2.0 / (9.0 * d));
    return d * term * term * term;
  };
  const double nis_threshold = chi2_95(static_cast<int>(z.size()));
  constexpr double nees_threshold = 9.488;

  const bool nis_failed = !(s_ok && std::isfinite(nis) && nis >= 0.0 && nis <= nis_threshold);
  const bool nees_failed = !(p_ok && std::isfinite(nees) && nees >= 0.0 && nees <= nees_threshold);
  if (nis_failed) nis_count_++;
  if (nees_failed) nees_count_++;
  data["nis_fail"] = nis_failed ? 1.0 : 0.0;
  data["nees_fail"] = nees_failed ? 1.0 : 0.0;
  total_count_++;
  last_nis = nis;

  double recent_rate = 1.0;
  if (window_size == 0) {
    recent_nis_failures.clear();
  } else {
    recent_nis_failures.push_back(nis_failed ? 1 : 0);
    while (recent_nis_failures.size() > window_size) {
      recent_nis_failures.pop_front();
    }
    const int recent_failures =
      std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
    const std::size_t denom = std::max<std::size_t>(20, recent_nis_failures.size());
    recent_rate = static_cast<double>(recent_failures) / static_cast<double>(denom);
  }

  if (innovation.size() >= 4) {
    data["residual_cx"] = innovation[0];
    data["residual_cy"] = innovation[1];
    data["residual_w"] = innovation[2];
    data["residual_h"] = innovation[3];
  }
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;

  return x;
}

}  // namespace 