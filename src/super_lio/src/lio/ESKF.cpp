#include "lio/ESKF.h"
#include "lio/params.h"

#include <Eigen/Eigenvalues>
#include <cstdlib>
#include <iomanip>

#include <glog/logging.h>

using namespace BASIC;

namespace LI2Sup{


/// [1] SEfB: P195：（7.37a） P203: (7.76a) (7.77a)  P220: Table 7-2 
/// [2] VSLAM14: P71: (4.26)  P73: (4.32)
/// [3] Proportional Derivative (PD) Control on the Euclidean Group.  A_matrix
/// [1] = [2] <===> [3]
static inline M3d RightJacobianSO3(const V3& ang_vel, const scalar& dt){
  static const bool use_legacy = std::getenv("LIO_LEGACY_SO3_JACOBIAN") != nullptr;
  const V3d w = ang_vel.template cast<double>();
  const double dt_d = static_cast<double>(dt);
  if (use_legacy) {
    const double ang_vel_norm = w.norm();
    if (ang_vel_norm < 1e-8) return M3d::Identity();
    const V3d r_axis = w / ang_vel_norm;
    const double r_ang = ang_vel_norm * dt_d;
    M3d K;
    K << 0.0, -r_axis[2], r_axis[1], r_axis[2], 0.0, -r_axis[0], -r_axis[1], r_axis[0], 0.0;
    const double a = (1 - std::cos(r_ang)) / r_ang;
    const double b = 1 - std::sin(r_ang) / r_ang;
    return M3d::Identity() - a * K + b * K * K;
  }

  // 与官方 c13c5de 一致：直接由 phi=w*dt 构造，并对小角度做 Taylor 展开。
  M3d Jr = M3d::Identity();
  if (!w.allFinite() || !std::isfinite(dt_d)) return Jr;
  const V3d phi = w * dt_d;
  const double theta = phi.norm();
  if (!std::isfinite(theta)) return Jr;
  M3d K;
  K << 0.0,     -phi.z(),  phi.y(),
       phi.z(),  0.0,     -phi.x(),
      -phi.y(),  phi.x(),  0.0;
  const M3d K2 = K * K;
  double A, B;
  if (theta < 1e-6) {
    const double theta2 = theta * theta;
    const double theta4 = theta2 * theta2;
    A = 0.5 - theta2 / 24.0 + theta4 / 720.0;
    B = 1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0;
  } else {
    const double theta2 = theta * theta;
    const double theta3 = theta2 * theta;
    A = (1.0 - std::cos(theta)) / theta2;
    B = (theta - std::sin(theta)) / theta3;
  }
  Jr = M3d::Identity() - A * K + B * K2;
  return Jr;
}


/// left jacobian
M3d A_matrix(const V3 & v){
  M3d res;
  double squaredNorm = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
	double norm = std::sqrt(squaredNorm);
	if(norm < 1e-6){
		res = M3d::Identity();
	}
	else{
    M3d K;
    K << 0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0;
		res = M3d::Identity() + (1 - std::cos(norm)) / squaredNorm * K 
        + (1 - std::sin(norm) / norm) / squaredNorm * K * K;
	}
  return res;
}


void ESKF::SetInitialConditions(Options options, const V3& init_bg, 
                                const V3& init_ba, const float imu_scale,
                                const V3& gravity) 
{
  std::lock_guard<std::recursive_mutex> lock(mtx_);
  BuildNoise(options);
  options_ = options;
  bg_ = init_bg;
  ba_ = init_ba;
  g_ = gravity;
  imu_scale_ = imu_scale;

  P_ = 1e-4 * M18::Identity();
  P_.template block<3, 3>(0, 0) = 0.1 * M_PI / 180.0 * M3::Identity();   // r

}


void ESKF::SetX(const SysState& x) {
  std::lock_guard<std::recursive_mutex> lock(mtx_);
  last_imu_time_ = x.timestamp;      // TODO: The timestamp update is not strictly consistent.
  current_time_ = last_imu_time_;
  R_ = x.R;
  p_ = x.p;
  v_ = x.v;
  bg_ = x.bg;
  ba_ = x.ba;
  fw_R_ = R_;
  fw_p_ = p_;
  fw_v_ = v_;
}

/// 仅更新主状态 (R/p/v/bg/ba)，不触碰 fw_R_/fw_p_/fw_v_，
/// 避免 IMU-rate fast_tf 前向预测链被打断
void ESKF::SetMainState(const SysState& x) {
  std::lock_guard<std::recursive_mutex> lock(mtx_);
  last_imu_time_ = x.timestamp;
  current_time_ = last_imu_time_;
  R_ = x.R;
  p_ = x.p;
  v_ = x.v;
  bg_ = x.bg;
  ba_ = x.ba;
}

/// 信任域回滚：撤销本次观测更新。状态与协方差都回到先验（否则协方差会被
/// 一次被否决的观测错误地收紧，导致后续过于自信），并同步高频前向链。
void ESKF::RollbackToState(const SysState& x, const COV& cov) {
  const BASIC::V3 current_gravity = GetGravity();
  RollbackToState(x, cov, current_gravity);
}

void ESKF::RollbackToState(const SysState& x, const COV& cov,
                           const BASIC::V3& gravity) {
  std::lock_guard<std::recursive_mutex> lock(mtx_);
  R_ = x.R;
  p_ = x.p;
  v_ = x.v;
  bg_ = x.bg;
  ba_ = x.ba;
  g_ = gravity;
  P_ = 0.5 * (cov + cov.transpose());
  // 只有高频前向链没有跑到本次观测时刻之后（process 线程基本跟得上）才重锚。
  // 滞后时 current_obs_time_ 远落后于 IMU 回调已推进到的 forward_time_，
  // 强行重锚等于把时间基准往回拽一整段滞后量，下一次 IMU 回调的 dt 立刻
  // 变成 20~65 s，触发"前向积分时间断档"并把 TF 链每帧重锚一次。
  if (forward_time_ < 0.0 || current_obs_time_ + 0.2 >= forward_time_) {
    fw_R_ = R_;
    fw_p_ = p_;
    fw_v_ = v_;
    forward_time_ = current_obs_time_;
  }
}


void ESKF::BuildNoise(const Options& options) {
  double et = options.gyro_var_;
  double ev = options.acce_var_;
  double eg = options.bias_gyro_var_;
  double ea = options.bias_acce_var_;

  double et2 = et;  // * et;
  double ev2 = ev;  // * ev;
  double eg2 = eg;  // * eg;
  double ea2 = ea;  // * ea;

  // set Q
  Q_.diagonal() << et2, et2, et2,    // ng: r
                   ev2, ev2, ev2,    // na: v  -> p
                   eg2, eg2, eg2,    // nbg: bg -> w -> r
                   ea2, ea2, ea2;    // nba: ba -> a -> v -> p
}

/// 状态更新：将误差状态 dx_ 叠加到名义状态上（旋转用左乘 Exp，平移/速度/bias 直接加）
void ESKF::Update() {
  R_ = R_ * SO3::Exp(dx_.template block<3, 1>(0, 0));
  p_ += dx_.template block<3, 1>(3, 0);
  v_ += dx_.template block<3, 1>(6, 0);

  bg_ += dx_.template block<3, 1>(9, 0);
  ba_ += dx_.template block<3, 1>(12, 0);

  // freeze_gravity：不更新重力方向（FAST-LIO 式固定竖直参考）。
  // 用于验证"世界系竖直缓慢转动"是否来自 g 状态的可动自由度。
  if (!g_kf_freeze_gravity) {
    g_ += dx_.template block<3, 1>(15, 0);
    g_ = g_gravity_norm * (g_.normalized());
  }

  // 同 RollbackToState：滞后时不把高频前向链的时间基准往回拽。
  if (forward_time_ < 0.0 || current_obs_time_ + 0.2 >= forward_time_) {
    fw_R_ = R_;
    fw_p_ = p_;
    fw_v_ = v_;
    forward_time_ = current_obs_time_;
  }
}


/// IMU 预测：前向传播名义状态 + 协方差，同时输出 IMU 和机器人位姿（供 fast_tf 使用）
bool ESKF::Predict(const IMUData& imu, DynamicState& state_imu, DynamicState& state_robot){
  std::lock_guard<std::recursive_mutex> lock(mtx_);
  if(!init_) {
    return false;
  }

  /// first time predict
  if(forward_time_ < 0){
    forward_time_ = imu.secs;
    forward_last_imu_ = imu;
    return false;
  }

  double dt = imu.secs - forward_time_;

  if(dt < 0 || dt > 0.2){
    // 前向积分基准必须在这里重新对齐。原实现直接 return，forward_time_ 停在旧值，
    // 之后的每一帧 dt 都会继续超限（dt 单调增大），IMU 侧的 TF/odom 会永久停摆，
    // 且只有 /map_save 触发的 ResetIMUIntegration() 才能解开 —— 重着陆造成的
    // 单次 IMU 断档（回调被饿死 > 200ms / 时间戳跳变）就会把整条链路锁死。
    forward_time_ = imu.secs;
    forward_last_imu_ = imu;
    static int warn_cnt = 0;
    if(++warn_cnt % 50 == 1){
      LOG(WARNING) << "[ESKF] IMU 前向积分时间断档 " << dt * 1000.0
                   << " ms，已重新对齐基准（累计 " << warn_cnt << " 次）";
    }
    return false;
  }

  V3 acc = 0.5 * (imu.acc + forward_last_imu_.acc);
  acc = imu_scale_ * acc;
  acc = acc - ba_;
  
  V3 gyr = 0.5 * (imu.gyr + forward_last_imu_.gyr) - bg_;
  V3 new_p = fw_p_ + fw_v_ * dt + 0.5 * (fw_R_.R() * acc) * dt * dt + 0.5 * g_ * dt * dt;
  V3 new_v = fw_v_ + fw_R_.R() * acc * dt + g_ * dt;
  SO3 new_R = fw_R_ * SO3::Exp(gyr , dt);

  fw_R_ = new_R;
  fw_v_ = new_v;
  fw_p_ = new_p;

  state_imu.time = imu.secs;
  state_imu.R = fw_R_.R_;
  state_imu.p = fw_p_;
  state_imu.v = fw_v_;
  state_imu.w = gyr;
  state_imu.a = acc;
  forward_time_ = imu.secs;
  forward_last_imu_ = imu;

  new_R.R_ = fw_R_.R_ * g_odom_robo.R_;
  new_p = fw_R_.R_ * ( - g_odom_robo.R_ * g_odom_robo.t_) + fw_p_;
  state_robot.time = imu.secs;
  state_robot.R = new_R.R_;
  state_robot.p = new_p;
  // todo: v, w, a

  return true;
}


void ESKF::UpdateGravity(const V3& acc_raw, double dt) {
  if (!options_.gravity_obs_en_ || !(dt > 0.0)) return;
  std::lock_guard<std::recursive_mutex> lock(mtx_);

  // 一阶低通：压掉震动高频，避免单个尖峰帧把权重打穿
  // 与 Predict 一致的单位换算（加速度计常以 g 输出，imu_scale_ 转为 m/s^2）
  const V3 acc_m = imu_scale_ * acc_raw;
  const double tau = std::max(1e-3, options_.acc_lpf_tau_);
  const double alpha = dt / (tau + dt);
  if (!acc_lpf_init_) {
    acc_lpf_ = acc_m;
    acc_lpf_init_ = true;
    return;
  }
  acc_lpf_ += alpha * (acc_m - acc_lpf_);

  const V3 gb = R_.R_.transpose() * g_;      // 机体系重力投影
  const V3 res = (acc_lpf_ - ba_) + gb;      // 准静态时应为 0
  const double amax = std::max(1e-3, options_.acc_max_);
  const double ratio = res.norm() / amax;
  const double wgt = 1.0 / (1.0 + ratio * ratio);
  if (wgt < 1e-3) return;                    // 动态/震动过强，本帧不用

  Eigen::Matrix<BASIC::scalar, 3, 18> H =
      Eigen::Matrix<BASIC::scalar, 3, 18>::Zero();
  H.template block<3, 3>(0, 0) = SO3::hat(-gb);    // d(h)/d(dtheta)
  H.template block<3, 3>(0, 12) = M3::Identity();  // d(h)/d(ba)

  // 激光信息量调制：h=1（lam1 充足）时 sigma 放大 10 倍、重力观测几乎关闭；
  // h→0（几何退化）时全力约束姿态。只用 lam1：实测 n_eff 调制会在 home3 末端
  // 误判（有效点少但几何良好），反而把正常轨迹拉崩。
  const double lam_ref = std::max(1e-6, options_.lidar_lam_ref_);
  const double h = std::min(1.0, std::max(0.0, lidar_lam1_ / lam_ref));
  const double sigma = options_.gravity_sigma_ * (1.0 + 9.0 * h) / std::sqrt(wgt);
  const M3 Rn = M3::Identity() * (sigma * sigma);

  const auto PHt = P_ * H.transpose();             // 18x3
  const M3 S = H * PHt + Rn;
  const auto K = PHt * S.inverse();                // 18x3
  dx_ = K * res;
  dx_.template segment<3>(15).setZero();           // g 不参与，避免与姿态混叠
  Update();
  P_ = P_ - K * H * P_;
  P_ = 0.5 * (P_ + P_.transpose());
}

bool ESKF::Predict(const IMUData& imu, double max_dt) {
  std::lock_guard<std::recursive_mutex> lock(mtx_);

  if(last_imu_time_ < 0){
    last_imu_time_ = imu.secs;
    last_imu_ = imu;
    return false;
  }

  if(imu.secs <= last_obs_time_){
    last_imu_time_ = imu.secs;
    last_imu_ = imu;
    return false;
  }
  
  current_time_ = imu.secs;

  double dt;
  if(last_imu_time_ < last_obs_time_){
    dt = imu.secs - last_obs_time_;
  }else if (imu.secs > current_obs_time_){
    dt = current_obs_time_ - last_imu_time_;
    current_time_ = current_obs_time_;
  }else{
    dt = imu.secs - last_imu_time_;
  }

  if(max_dt > 0.0 && dt > max_dt){
    // 断档冻结：中间丢了数据，若照常用「断档前的冲击加速度」把这整段时长积分掉，
    // 位置会跳几米、速度会跳几 m/s，之后再也拉不回来。这里只对齐时间基准，
    // 状态/协方差保持不动（断档期无观测，不做外推是唯一不引入虚假运动的选择）。
    current_time_ = imu.secs;
    last_imu_time_ = imu.secs;
    last_imu_ = imu;
    static int gap_log_cnt = 0;
    if(++gap_log_cnt % 20 == 1){
      LOG(WARNING) << "[ESKF] IMU dt=" << dt * 1000.0 << " ms 超过上限 "
                   << max_dt * 1000.0 << " ms，本段不积分（累计 " << gap_log_cnt << " 次）";
    }
    return true;
  }

  V3 acc = 0.5 * (imu.acc + last_imu_.acc);
  acc = imu_scale_ * acc;
  acc = acc - ba_;
  body_omega_ = 0.5 * (imu.gyr + last_imu_.gyr) - bg_;
  M3 Jr_dt = (dt * RightJacobianSO3(body_omega_, dt)).cast<scalar>();   // J_l(-phi) = J_r(phi)

  M3 R_m3 = R_.R_;
  M3 R_dt = R_m3 * dt;

  F_X f_x = F_X::Identity();
  f_x.template block<3, 3>(0, 0) = SO3::Exp(-body_omega_, dt).R_;
  f_x.template block<3, 3>(0, 9) = - Jr_dt;
  f_x.template block<3, 3>(3, 6) = M3::Identity() * dt;
  f_x.template block<3, 3>(6, 0) = - R_m3 * SO3::hat(acc) * dt;
  f_x.template block<3, 3>(6, 12) = - R_dt;
  f_x.template block<3, 3>(6, 15) = M3::Identity() * dt;
  

  F_W f_w = F_W::Zero();
  f_w.template block<3, 3>(0, 0) = - Jr_dt;
  f_w.template block<3, 3>(6, 3) = - R_dt;                 // v -> na
  f_w.template block<3, 3>(9, 6) = M3::Identity() * dt;    // ba
  f_w.template block<3, 3>(12, 9) = M3::Identity() * dt;   // bg

  P_ = f_x * P_ * f_x.transpose() + f_w * Q_ * f_w.transpose();
  static double diag_first_obs = -1.0;
  if (diag_first_obs < 0.0 && current_obs_time_ > 0.0) diag_first_obs = current_obs_time_;
  if (std::getenv("LIO_EARLY_STATE_DIAG") && current_obs_time_ == diag_first_obs) {
    static int diag_predict_n = 0;
    static double diag_predict_dt = 0.0;
    ++diag_predict_n;
    diag_predict_dt += dt;
    if (diag_predict_n <= 3 || diag_predict_n % 20 == 0) {
      LOG(INFO) << std::scientific << std::setprecision(12)
                << "[EarlyPredict] n=" << diag_predict_n << " dt=" << dt
                << " sum_dt=" << diag_predict_dt << " imu_t=" << imu.secs
                << " last_imu_t=" << last_imu_time_ << " obs_t=" << current_obs_time_;
    }
  }

  global_acc_ = R_.R() * acc + g_;
  p_ = p_ + v_ * dt + 0.5 * global_acc_ * dt * dt;
  v_ = v_ + global_acc_ * dt;
  R_ = R_ * SO3::Exp(body_omega_, dt);

  // 重力观测：在状态传播后执行，用加速度计方向约束 roll/pitch
  UpdateGravity(imu.acc, dt);

  last_imu_time_ = imu.secs;
  last_imu_ = imu;
  return true;
}


const int STATE_DIM = 18;

/// 观测更新：迭代 ESKF，使用信息矩阵形式避免双求逆，
/// 每次迭代仅一次 18x18 矩阵求逆（Yk = G^{-T} * Y_pred * G^{-1} + HTRH）
bool ESKF::UpdateObserve(ESKF::ObsFunc obs) {
  // 与 IMU 回调线程的 Predict 互斥；obs 内会嵌套调用 Get*（递归锁）
  std::lock_guard<std::recursive_mutex> lock(mtx_);

  // propagated state
  SO3 R_pred = R_;
  V3  p_pred = p_;
  V3  v_pred = v_;
  V3  bg_pred = bg_;
  V3  ba_pred = ba_;
  V3  g_pred = g_;

  M18 P_pred = P_;

  M6 HTVH;
  V6 HTVr;

  M18 Pk = M18::Zero();
  M18 Qk = M18::Zero();
  M18 K_x = M18::Zero();

  need_converge_ = false;

  int used_iters = 0;
  for (int iter = 0; iter < options_.num_iterations_; ++iter) {
    used_iters = iter + 1;
    if (iter > 2) {
      need_converge_ = true;
    }

    obs(GetKFState(), HTVH, HTVr);

    V18 dx_prior = V18::Zero();
    dx_prior.template block<3,1>(0,0)  = (R_pred.inverse() * R_).log_vee();
    dx_prior.template block<3,1>(3,0)  = p_  - p_pred;
    dx_prior.template block<3,1>(6,0)  = v_  - v_pred;
    dx_prior.template block<3,1>(9,0)  = bg_ - bg_pred;
    dx_prior.template block<3,1>(12,0) = ba_ - ba_pred;
    dx_prior.template block<3,1>(15,0) = g_  - g_pred;

    M18 G_prior = M18::Identity();

    M3 J_prior = M3::Identity()
               - 0.5 * SO3::hat(dx_prior.template block<3,1>(0,0));

    G_prior.template block<3,3>(0,0) = J_prior;

    Pk = G_prior * P_pred * G_prior.transpose();

    dx_prior = G_prior * dx_prior;

    // H^T R^{-1} H
    M18 HTRH = M18::Zero();
    HTRH.template block<6,6>(0,0) = HTVH;

    // 与官方一致：直接在当前迭代先验 Pk 上叠加观测信息并求逆。
    M18 Yk = Pk.inverse() + HTRH;
    Qk = Yk.inverse();

    V18 b = V18::Zero();
    b.template head<6>() = HTVr;

    K_x = Qk * HTRH;
    dx_ = Qk * b + (K_x - M18::Identity()) * dx_prior;

    Update();

    if (std::getenv("LIO_EARLY_STATE_DIAG") && current_obs_time_ > 946685458.2 &&
        current_obs_time_ < 946685460.0) {
      LOG(INFO) << std::scientific << std::setprecision(12)
                << "[EarlyDx] t=" << current_obs_time_ << " iter=" << iter
                << " prior_p=" << dx_prior.segment<3>(3).transpose()
                << " prior_v=" << dx_prior.segment<3>(6).transpose()
                << " dx_p=" << dx_.segment<3>(3).transpose()
                << " dx_v=" << dx_.segment<3>(6).transpose()
                << " p=" << p_.transpose() << " v=" << v_.transpose()
                << " Pp=" << P_pred(3,3) << " Pv=" << P_pred(6,6)
                << " Qp=" << Qk(3,3) << " Qv=" << Qk(6,6);
    }

    // 埋点：本帧实际迭代信息（不影响滤波）
    last_dx_inf_ = dx_.lpNorm<Eigen::Infinity>();
    last_qk_finite_ = Qk.allFinite();
    if (debug_) {
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 18, 18>> es(Yk.cast<double>());
      if (es.info() == Eigen::Success) {
        const double ev_max = es.eigenvalues().maxCoeff();
        const double ev_min = std::max(1e-12, es.eigenvalues().minCoeff());
        last_cond_yk_ = ev_max / ev_min;
      } else {
        last_cond_yk_ = -1.0;
      }
    }

    if (dx_.lpNorm<Eigen::Infinity>() < options_.quit_eps_ && iter > 0) {
      break;
    }
  }
  last_iters_ = used_iters;

  P_ = Qk;

  M18 G_reset = M18::Identity();
  M3 J_reset = M3::Identity()
             - 0.5 * SO3::hat(dx_.template block<3,1>(0,0));

  G_reset.template block<3,3>(0,0) = J_reset;

  P_ = G_reset * P_ * G_reset.transpose();

  P_ = 0.5 * (P_ + P_.transpose());

  dx_.setZero();

  last_obs_time_ = current_obs_time_;
  return true;
}


/// 通用 m 维外部观测：与 UpdateObserve 同一套迭代信息滤波数学，
/// 唯一区别是 H/r/Rm 由外部给定（列序与 18 维误差状态一致），
/// 不再把观测硬编码在状态 0-5 上。用于视觉等传感器写回 ESKF。
bool ESKF::UpdateObserveFull(const ESKF::ObsFuncFull& obs) {
  std::lock_guard<std::recursive_mutex> lock(mtx_);

  SO3 R_pred = R_;
  V3  p_pred = p_;
  V3  v_pred = v_;
  V3  bg_pred = bg_;
  V3  ba_pred = ba_;
  V3  g_pred = g_;

  M18 P_pred = P_;
  M18 Y_pred = P_pred.inverse();

  M18 Qk = M18::Zero();
  M18 K_x = M18::Zero();

  need_converge_ = false;

  int used_iters = 0;
  for (int iter = 0; iter < options_.num_iterations_; ++iter) {
    used_iters = iter + 1;
    if (iter > 2) {
      need_converge_ = true;
    }

    Eigen::MatrixXd H;
    Eigen::VectorXd r;
    Eigen::MatrixXd Rm;
    obs(GetKFState(), H, r, Rm);

    const int m = static_cast<int>(r.size());
    if (m <= 0 || H.rows() != m || H.cols() != 18 ||
        Rm.rows() != m || Rm.cols() != m) {
      LOG(WARNING) << "[ESKF] UpdateObserveFull 维度非法 (m=" << m
                   << ", H=" << H.rows() << "x" << H.cols()
                   << ", R=" << Rm.rows() << "x" << Rm.cols() << ")，跳过本次注入";
      return false;
    }

    V18 dx_prior = V18::Zero();
    dx_prior.template block<3,1>(0,0)  = (R_pred.inverse() * R_).log_vee();
    dx_prior.template block<3,1>(3,0)  = p_  - p_pred;
    dx_prior.template block<3,1>(6,0)  = v_  - v_pred;
    dx_prior.template block<3,1>(9,0)  = bg_ - bg_pred;
    dx_prior.template block<3,1>(12,0) = ba_ - ba_pred;
    dx_prior.template block<3,1>(15,0) = g_  - g_pred;

    M18 G_prior = M18::Identity();
    M3 J_prior = M3::Identity()
               - 0.5 * SO3::hat(dx_prior.template block<3,1>(0,0));
    G_prior.template block<3,3>(0,0) = J_prior;

    dx_prior = G_prior * dx_prior;

    // 信息形式：H^T R^{-1} H 与 H^T R^{-1} r
    const Eigen::MatrixXd Rinv = Rm.inverse();
    M18 HTRH = (H.transpose() * Rinv * H).cast<scalar>();
    V18 b    = (H.transpose() * Rinv * r).cast<scalar>();

    M18 G_inv = M18::Identity();
    G_inv.template block<3,3>(0,0) = J_prior.inverse();
    M18 Yk = G_inv.transpose() * Y_pred * G_inv + HTRH;
    Qk = Yk.inverse();

    K_x = Qk * HTRH;
    dx_ = Qk * b + (K_x - M18::Identity()) * dx_prior;

    Update();

    last_dx_inf_ = dx_.lpNorm<Eigen::Infinity>();
    last_qk_finite_ = Qk.allFinite();

    if (dx_.lpNorm<Eigen::Infinity>() < options_.quit_eps_ && iter > 0) {
      break;
    }
  }
  last_iters_ = used_iters;

  P_ = Qk;

  M18 G_reset = M18::Identity();
  M3 J_reset = M3::Identity()
             - 0.5 * SO3::hat(dx_.template block<3,1>(0,0));
  G_reset.template block<3,3>(0,0) = J_reset;

  P_ = G_reset * P_ * G_reset.transpose();
  P_ = 0.5 * (P_ + P_.transpose());

  dx_.setZero();

  last_obs_time_ = current_obs_time_;
  return true;
}


void ESKF::ResetIMUIntegration() {
  std::lock_guard<std::recursive_mutex> lock(mtx_);
  forward_time_ = -1;
  forward_last_imu_ = IMUData();
  fw_R_ = R_;
  fw_p_ = p_;
  fw_v_ = v_;

  last_imu_time_ = -1.0;
  last_imu_ = IMUData();
  last_obs_time_ = 0.0;
  current_obs_time_ = 0.0;
  current_time_ = 0.0;
}

}