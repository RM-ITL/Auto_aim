#include "full_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace motion_model
{
ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  data["residual_yaw"] = 0.0;
  data["residual_pitch"] = 0.0;
  data["residual_distance"] = 0.0;
  data["residual_angle"] = 0.0;
  // 逐维归一化残差 residual[i]/sqrt(S(i,i))：一致时每维应 ~N(0,1)。
  // 若 R 的距离项与 yaw 项对调，这里会看到 nres_distance 与 nres_angle 的量级明显偏离 1。
  data["nres_yaw"] = 0.0;
  data["nres_pitch"] = 0.0;
  data["nres_distance"] = 0.0;
  data["nres_angle"] = 0.0;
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

  // pre-fit 新息：更新前用先验状态 x̂⁻ 与先验协方差 P⁻ 计算。
  // 卡方检验(NIS)与卡尔曼增益复用同一套 (innovation, S_ldlt)，保证二者数值口径完全一致。
  Eigen::VectorXd innovation = z_subtract(z, h(x));  // 此刻 x 仍是先验 x̂⁻
  Eigen::MatrixXd S = H * P * H.transpose() + R;      // 此刻 P 仍是先验 P⁻
  const Eigen::MatrixXd S_sym = 0.5 * (S + S.transpose());
  Eigen::LDLT<Eigen::MatrixXd> S_ldlt(S_sym);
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

  x = x_add(x, K * innovation);  // 复用 pre-fit 新息，滤波输出与原实现一致

  /// 卡方检验（pre-fit 口径）
  // 注：这不是真 NEES(缺真值 x_true)，仅为更新步长的归一化量，参考用。
  // 对含零方差冻结维（如基地目标 P0(9,9)=P0(10,10)=0）对称化加极小正则并走 LDLT，彻底避免 P.inverse() 产生 NaN/Inf。
  const Eigen::VectorXd dx = x - x_prior;
  const Eigen::MatrixXd P_reg = 0.5 * (P + P.transpose()) + 1e-12 * I;
  const Eigen::LDLT<Eigen::MatrixXd> P_ldlt(P_reg);
  const bool p_ok =
    P_reg.allFinite() && P_ldlt.info() == Eigen::Success &&
    P_ldlt.isPositive() && P_ldlt.vectorD().minCoeff() > 0.0;
  double nees = p_ok ? static_cast<double>(dx.transpose() * P_ldlt.solve(dx))
                     : std::numeric_limits<double>::quiet_NaN();

  // 卡方检验阈值按观测维数动态确定（95% 上分位）：
  // dim z = 4 → χ²(4) = 9.488；dim z = 8（联合四角 UV）→ χ²(8) = 15.507；
  // dim z = 9（单板 8D UV + 1D 左右灯条深度差）→ χ²(9) = 16.919；
  // 其余维度采用 Wilson-Hilferty 95% 近似（z_0.95 = 1.6448536）。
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
    data["residual_yaw"] = innovation[0];
    data["residual_pitch"] = innovation[1];
    data["residual_distance"] = innovation[2];
    data["residual_angle"] = innovation[3];
  }
  // 逐维归一化新息：innovation[i]/sqrt(S(i,i))，pre-fit 口径。一致时每维应 ~N(0,1)。
  const char * nres_keys[4] = {"nres_yaw", "nres_pitch", "nres_distance", "nres_angle"};
  for (int i = 0; i < innovation.size() && i < 4; ++i) {
    double var = S(i, i);
    data[nres_keys[i]] = innovation[i] / std::sqrt(var > 1e-12 ? var : 1e-12);
  }
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;

  return x;
}

bool ExtendedKalmanFilter::eval_nis_ldlt(
  const Eigen::VectorXd & innovation, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  double & out_nis) const
{
  out_nis = std::numeric_limits<double>::quiet_NaN();
  if (!innovation.allFinite() || !H.allFinite() || !R.allFinite() || !P.allFinite()) {
    return false;
  }
  if (
    H.rows() <= 0 || P.rows() <= 0 ||
    H.cols() != P.rows() || P.rows() != P.cols() || H.rows() != R.rows() ||
    R.rows() != R.cols() || innovation.size() != H.rows()) {
    return false;
  }

  const Eigen::MatrixXd S = H * P * H.transpose() + R;
  const Eigen::MatrixXd S_sym = 0.5 * (S + S.transpose());
  if (!S_sym.allFinite()) {
    return false;
  }
  const Eigen::LDLT<Eigen::MatrixXd> S_ldlt(S_sym);
  const bool s_ok =
    S_ldlt.info() == Eigen::Success &&
    S_ldlt.isPositive() &&
    S_ldlt.vectorD().minCoeff() > 1e-12;
  if (!s_ok) {
    return false;
  }

  const double nis = static_cast<double>(innovation.transpose() * S_ldlt.solve(innovation));
  if (!std::isfinite(nis) || nis < 0.0) {
    return false;
  }
  out_nis = nis;
  return true;
}

void ExtendedKalmanFilter::record_nis_failure(double nis)
{
  nis_count_++;
  last_nis = nis;
  data["nis"] = nis;
  data["nis_fail"] = 1.0;

  if (window_size == 0) {
    recent_nis_failures.clear();
    data["recent_nis_failures"] = 1.0;
    return;
  }
  recent_nis_failures.push_back(1);
  while (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }
  const int recent_failures =
    std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  const std::size_t denom = std::max<std::size_t>(20, recent_nis_failures.size());
  data["recent_nis_failures"] = static_cast<double>(recent_failures) / static_cast<double>(denom);
}

bool ExtendedKalmanFilter::update_gated(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  double nis_limit, bool record_rejection,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  const Eigen::VectorXd zp = h(x);
  const Eigen::VectorXd innovation = z_subtract(z, zp);
  double nis = std::numeric_limits<double>::quiet_NaN();
  const bool nis_ok = eval_nis_ldlt(innovation, H, R, nis);
  if (!nis_ok || !std::isfinite(nis_limit) || nis > nis_limit) {
    if (record_rejection) {
      record_nis_failure(nis);
    }
    return false;
  }

  update(z, H, R, [&](const Eigen::VectorXd &) { return zp; }, z_subtract);
  return true;
}

}  // namespace 