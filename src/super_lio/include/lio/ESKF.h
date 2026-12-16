#ifndef ESKF_HPP_
#define ESKF_HPP_

#include <mutex>
#include <atomic>

#include "basic/alias.h"
#include "basic/Manifold.h"
#include "common/ds.h"
#include "params.h"


namespace LI2Sup{

class ESKF {
public:
  using Ptr   = std::shared_ptr<ESKF>;
                                                  //         0 3 6 9 12 15
  using STATE = Eigen::Matrix<BASIC::scalar, 18, 1>;     //Flatten: R p v bg ba g. 
  using STATE_DOF = Eigen::Matrix<BASIC::scalar, 17, 1>; //Flatten: R p v bg ba g_2.
  using NOISE = Eigen::Matrix<BASIC::scalar, 12, 12>;
  using COV   = Eigen::Matrix<BASIC::scalar, 18, 18>;
  using F_X   = Eigen::Matrix<BASIC::scalar, 18, 18>;
  using F_W   = Eigen::Matrix<BASIC::scalar, 18, 12>;


  struct Options {
    Options(){}
    int num_iterations_ = 3;
    double quit_eps_ = 1e-6;

    double gyro_var_ = 1e-5;
    double acce_var_ = 1e-2;
    double bias_gyro_var_ = 1e-6;
    double bias_acce_var_ = 1e-4;

    /// 重力观测（加速度计方向约束 roll/pitch）：始终启用，权重远低于激光
    bool   gravity_obs_en_ = false;
    double acc_max_ = 2.5;        // 权重半衰点 (m/s^2)，按平台配置
    double acc_lpf_tau_ = 0.08;   // 加速度一阶低通时间常数 (s)，压震动尖峰
    double gravity_sigma_ = 0.5;  // 等效观测噪声 (m/s^2)，激光健康时实际放大 10x
    double lidar_lam_ref_ = 1.0e4;  // 激光 lam1 参考值（实测 home 场景最优）
  };


  struct KFState{
    bool need_converge = true;
    BASIC::SE3  pose;
  };


  ESKF(Options option = Options()) : options_(option) { BuildNoise(option); }

  ESKF(Options options, const BASIC::V3& init_bg, const BASIC::V3& init_ba, const BASIC::V3& gravity = BASIC::V3(0, 0, -9.8))
      : options_(options) {
    BuildNoise(options);
    bg_ = init_bg;
    ba_ = init_ba;
    g_ = gravity;
  }

  void SetInitialConditions(Options options, const BASIC::V3& init_bg, const BASIC::V3& init_ba, const float imu_scale = 1.0,
                            const BASIC::V3& gravity = BASIC::V3(0, 0, -9.8));

  /// max_dt > 0 时启用断档冻结：dt 超过 max_dt 说明中间丢数据，
  /// 只对齐时间基准、不做积分（用断档期的平均加速度外推会产生米级跳变）。
  bool Predict(const IMUData& imu, double max_dt = -1.0);

  /// 重力观测：用机体系加速度计方向约束 roll/pitch（yaw 不可观）。
  /// 残差 r = (a_raw - ba) + R^T g，准静态时为 0；权重随 |r|/acc_max 单调下降，
  /// 动态或震动尖峰时自动让位。只更新姿态与 ba，不动 g（避免与姿态混叠）。
  void UpdateGravity(const BASIC::V3& acc_raw, double dt);

  /// 运行时更新重力观测参数（ROS 参数在 ESKF 构造之后才加载）
  void setGravityParams(bool en, double amax, double tau, double sigma) {
    options_.gravity_obs_en_ = en;
    options_.acc_max_ = amax;
    options_.acc_lpf_tau_ = tau;
    options_.gravity_sigma_ = sigma;
  }

  /// 最近一帧激光有效点数（供协方差发布侧做失效膨胀）
  double GetLidarNEff() const { return lidar_n_eff_; }

  /// 激光信息量：归一化最小特征值 + 有效点数，用于连续调制重力观测强度
  void setLidarInfo(double lam1, double n_eff) {
    lidar_lam1_ = lam1;
    lidar_n_eff_ = n_eff;
  }

  using ObsFunc = std::function<void(const KFState& kf_state, BASIC::M6& HT_Vinv_H, BASIC::V6& HT_Vinv_r)>;
  bool UpdateObserve(ObsFunc obs);

  /// 通用 m 维外部观测（视觉等）：与上面 6 维路径完全独立，既有路径逐位不变。
  ///   H : m×18，误差状态列序 R(0-2) p(3-5) v(6-8) bg(9-11) ba(12-14) g(15-17)
  ///   r : m×1，残差 z ⊖ h(x)（r=0 表示与当前预测一致）
  ///   Rm: m×m，观测噪声协方差
  /// 回调在每次迭代内被调用，可用当前状态重算 H/r（视觉旋转残差依赖 bg）。
  using ObsFuncFull = std::function<void(const KFState& kf_state,
                                         Eigen::MatrixXd& H,
                                         Eigen::VectorXd& r,
                                         Eigen::MatrixXd& Rm)>;
  bool UpdateObserveFull(const ObsFuncFull& obs);

  double GetTime() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return current_time_;
  }

  bool IsInitialized() const { return init_.load(std::memory_order_acquire); }

  SysState GetSysState() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return SysState(current_time_, R_, p_, v_, bg_, ba_);
  }

  NavState GetNavState() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return NavState(current_time_, R_, p_, v_);
  }

  DynamicState GetDynamicState() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return DynamicState(current_time_, R_.R_, p_, v_, body_omega_, global_acc_);
  }

  KFState GetKFState() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return KFState{need_converge_, GetSE3()};
  }

  Pose_t   GetPoseT() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return Pose_t(current_time_, R_, p_);
  }

  COV GetCov() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return P_;
  }

  /// 位置/速度后验方差对角（p 取 3..5，v 取 6..8），均为世界系。
  /// 只取对角，避免 18x18 跨线程拷贝。
  /// 注意偏移量的适用条件：STATE 注释 `R p v bg ba g` 对应 18 维形式
  /// (offset 0/3/6/9/12/15)。而 UpdateObserve 中 `dx_.segment<16>(15)` 与
  /// `G_reset.block<16,16>(15,15)` 表明 g 为流形上的 3 参数、末位是冗余标量
  /// (即 15+3=18)。当 g 退化为 2 参数（共 17 维，见 STATE_DOF）时
  /// 3..5 / 6..8 仍然正确（g 在末尾，不影响其之前分量的偏移），
  /// 但若将来改动状态拼接顺序，必须重新核对本函数的下标。
  BASIC::V6 GetCovDiagPV() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    BASIC::V6 d;
    d << P_(3, 3), P_(4, 4), P_(5, 5), P_(6, 6), P_(7, 7), P_(8, 8);
    return d;
  }

  /// 旋转后验方差对角（0..2），对应机体系左扰动误差，非世界系欧拉角。
  BASIC::V3 GetCovDiagRot() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    BASIC::V3 d;
    d << P_(0, 0), P_(1, 1), P_(2, 2);
    return d;
  }

  /// true 表示本次观测更新把迭代次数用满仍未在 quit_eps_ 上收敛，
  /// 即该帧后验不可信（退化场景/初值偏差大）。见 UpdateObserve 中 iter > 2 的置位。
  bool NeedConverge() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return need_converge_;
  }

  /// ===== 埋点（lio.debug.level > 0 时由 SuperLIO 读取写 CSV）=====
  void SetDebug(bool on) { debug_ = on; }

  /// M.31 运行时更新连续时间加速度噪声（场景自动档用）。
  /// 只重建过程噪声 Q_ 的对角阵，不动 P_/名义状态；调用方须保证它在
  /// Predict 线程之外（当前只在 Observe 内调用，同线程）。
  /// na 直接对应 Q_ 的速度分量（BuildNoise 内部 ev = acce_var_，不做平方），
  /// 因此 na 越大 → IMU 越不可信 → 雷达权重相对越大。
  void SetAcceVar(double acce_var) {
    if (!(acce_var > 0.0)) return;
    options_.acce_var_ = acce_var;
    BuildNoise(options_);
  }
  int GetLastIters() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return last_iters_;
  }
  double GetLastDxInf() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return last_dx_inf_;
  }
  double GetLastCondYk() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return last_cond_yk_;
  }
  bool GetLastQkFinite() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return last_qk_finite_;
  }
  float GetImuScale() const { return imu_scale_; }

  BASIC::SE3 GetSE3() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return BASIC::SE3(R_, p_);
  }

  void SetObsTime(const double obs_time) {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    current_obs_time_ = obs_time;
  }
  void SetLastObsTime(const double obs_time) {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    last_obs_time_ = obs_time;
  }

  void SetX(const SysState& x);

  /// 仅更新主状态 (R/p/v/bg/ba)，不触碰 fw_R_/fw_p_/fw_v_，
  /// 避免 IMU-rate fast_tf 前向预测链被打断
  void SetMainState(const SysState& x);

  /// 信任域回滚：撤销本次观测更新，恢复先验状态、先验协方差与高频前向链
  /// （fw_R_/fw_p_/fw_v_），但不动任何时间戳 —— 时间戳由 IMU 原始序列推进。
  void RollbackToState(const SysState& x, const COV& cov);

  /// Same as above, but also restores gravity for external observations whose
  /// 18-dimensional update may modify g. Existing two-parameter callers retain
  /// their previous behavior.
  void RollbackToState(const SysState& x, const COV& cov, const BASIC::V3& gravity);

  void SetCov(const COV& cov) {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    P_ = cov;
  }

  BASIC::V3 GetGravity() const {
    std::lock_guard<std::recursive_mutex> lock(mtx_);
    return g_;
  }

  void ResetIMUIntegration();

  // 跨线程标记（IMU 回调与 process 线程并发读写），用原子避免数据竞争
  std::atomic<bool> init_{false};
  bool Predict(const IMUData& imu, DynamicState& state_imu, DynamicState& state_robot);

private:
  void BuildNoise(const Options& options);
  void Update();
  
  bool  need_converge_  = true;
  float imu_scale_ = 1.0;

  // 埋点状态（只读导出，不参与滤波）
  bool   debug_ = false;
  int    last_iters_ = 0;
  double last_dx_inf_ = 0.0;
  double last_cond_yk_ = 0.0;        // Yk 特征值条件数（仅 debug 时计算）
  bool   last_qk_finite_ = true;
  IMUData last_imu_;
  double current_time_ = 0.0;
  double last_imu_time_ = -1.0;
  double last_obs_time_ = 0.0;
  double current_obs_time_ = 0.0;

  // nominal state
  BASIC::SO3 R_;
  BASIC::V3 p_ = BASIC::V3::Zero();
  BASIC::V3 v_ = BASIC::V3::Zero();
  BASIC::V3 bg_ = BASIC::V3::Zero();
  BASIC::V3 ba_ = BASIC::V3::Zero();
  BASIC::V3 g_{0, 0, - (BASIC::scalar)g_gravity_norm};
  BASIC::V3 global_acc_  = BASIC::V3::Zero();
  BASIC::V3 body_omega_  = BASIC::V3::Zero();

  STATE dx_ = STATE::Zero();
  /// 重力观测的低通状态（仅诊断/观测用）
  BASIC::V3 acc_lpf_ = BASIC::V3::Zero();
  bool acc_lpf_init_ = false;
  double lidar_lam1_ = 0.0;   // 最近一帧激光归一化最小特征值
  double lidar_n_eff_ = 0.0;  // 最近一帧有效点数

  COV P_ = COV::Identity();

  NOISE Q_ = NOISE::Zero();

  Options options_;

  // IMU 回调线程(eskf_->Predict)与 process 线程(Predict/UpdateObserve)并发，
  // 所有修改/读取内部状态的方法持同一把递归锁（UpdateObserve 内会嵌套调用 getter）
  mutable std::recursive_mutex mtx_;

  double  forward_time_ = -1;
  IMUData forward_last_imu_;
  BASIC::SO3 fw_R_;
  BASIC::V3 fw_p_ = BASIC::V3::Zero();
  BASIC::V3 fw_v_ = BASIC::V3::Zero();
};


}


#endif