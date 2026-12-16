

#include "lio/params.h"

using namespace std;
using namespace BASIC;

namespace LI2Sup{

  const std::string g_root_dir = std::string(ROOT);
  std::atomic<bool> g_flag_run = true; 
  bool g_flg_map_init = true;

  /// evaluation
  bool g_time_eva = false;

  bool   g_save_map;
  bool   g_if_filter; 
  string g_save_map_dir;
  string g_map_name;
  float  g_map_ds_size;
  int    g_pcd_save_interval;
  string g_pcd_prefix;
  
  string g_imu_topic;
  string g_lidar_topic;
  
  /// QoS settings
  bool g_imu_qos_reliable = true;
  bool g_lidar_qos_reliable = true;

  int    g_lidar_type;
  float  g_blind2;
  float  g_maxrange2;
  int    g_filter_rate;
  int    g_filter_offset = 0;
  bool   g_enable_filter_offset = true;
  bool   g_enable_downsample;
  float  g_voxel_fliter_size;
  bool   g_intensity_filter_en = false;
  float  g_intensity_min = 0.0f;
  int    g_lidar_channels = 0;
  int    g_full_column_interval = 0;

  int    g_imu_type;
  double g_gravity_norm = 9.7946;
  double g_imu_na;
  double g_imu_ng;
  double g_imu_nba;
  double g_imu_nbg = 0.003;   // 陀螺零偏随机游走：实测 bg 一趟可漂 0.025 rad/s，
                              // 1e-4 只允许其 1/500，滤波器跟不上；3e-3 才可自收敛
  double g_imu_gyr_scale = 1.0;
  double g_lidar_time_offset = 0.0;

  SE3 g_lidar_imu;
  bool g_apply_lidar_imu_extrinsic = false;  // 诊断：恢复原版 LiDAR→IMU 点变换
  SE3 g_odom_robo;
  M3  g_lidar_robo_yaw;

  /// hash_map
  std::size_t g_ivox_capacity = 100000;
  float       g_ivox_resolution = 0.5;

  /// M.29 地图哈希尖峰治理（默认开：只改桶数量，不改行为）
  bool   g_map_hash_reserve_en = true;
  int    g_map_hash_reserve_size = 0;

  /// 平面拟合邻域大小（默认 8 = 当前量产行为，装载时钳到 [4, 8]）
  int    g_plane_knn_k = 8;

  /// kf
  int g_kf_type = 1;                // 1: ESKF, 2: InESKF
  int g_kf_max_iterations = 4;
  bool g_kf_align_gravity = true;
  bool g_kf_freeze_gravity = false;
  int g_ref_gravity_axis = 2;       // 0: +X, 1: +Y, 2: -Z (default)
  double g_kf_quit_eps;
  bool g_kf_dynamic_start = false;  // true: 强制 bg0=0；默认 false，保留初始化窗口均值
  int g_kf_init_imu_samples = 60;  // 零偏/重力只使用前 N 个 IMU，避免整批长度随调度变化
  double g_kf_init_gyro_mean_max = 0.30;  // 平均角速度模长/Z 轴门限，rad/s
  bool g_kf_init_motion_zero_bg_en = false;  // 官方行为：始终使用初始化窗口均值；旧运动清零策略需显式开启
  bool g_kf_init_bg_override_en = false;  // 仅诊断 A/B：强制 bg0
  V3 g_kf_init_bg_override = V3::Zero();

  /// submap 
  double g_submap_resolution;
  int    g_submap_capacity;

  /// output
  bool g_2_robot    = false;
  bool g_2_plan_env_world = false; 
  bool g_2_plan_env_body  = false;
  bool g_2_ml_map = false;
  bool g_visual_map = true;
  bool g_visual_dense = false;
  bool g_visual_map_body = false;
  bool g_visual_dense_body = false;
  int  g_pub_step;
  bool g_footprint_pub_en = true;
  bool g_odom_cov_en = false;
  string g_tf_base_footprint_frame = "base_footprint";
  string g_world_frame = "world";
  string g_imu_frame = "imu";
  string g_map_save_service_topic = "/map_save";

  /// for planner
  bool g_planner_enable;

  /// lio only undistort mode
  bool g_lio_only_undistort = false;

  /// downsample only mode (highest priority)
  bool g_downsample_only = false;

  ResidualType g_residual_type = PROB;

  /// for relocation
  bool g_update_map = false;
  double g_init_px, g_init_py, g_init_pz, g_init_roll, g_init_pitch, g_init_yaw;

  /// observe
  double g_plane_fit_threshold = 0.15;

  double g_obs_weight = 1000.0;
  double g_obs_rot_weight = 1.0;
  // 实验：距离自适应测量方差（对齐官方 FAST-LIO2）：σ²(r)=dept_err²+(beam_err·r)²。
  // beam_err=0 表示关闭（常数权重，原行为）。
  double g_beam_err = 0.0;
  double g_dept_err = 0.02;
  double g_huber_delta_base = 0.05;
  double g_huber_delta_scale = 0.003;
  double g_ground_weight = 0.0;
  double g_obs_dist_k = 0.0;
  double g_thresh_motion_k = 0.0;
  bool   g_delta_interp_en = false;
  bool   g_delta_correction_en = true;  // 默认保留当前行为；原版一致性实验可关闭
  bool   g_deskew_slerp_en = false;     // 诊断：使用传播姿态 SLERP（原版）而非角速度二阶近似
  bool   g_deskew_keep_uncovered = false;  // 诊断：IMU 覆盖外点保留为原始 body 点（原版）

  /// 退化检测 + 参数自适应（默认全关 = 原行为）
  bool   g_degeneracy_detect_en = false;
  double g_degeneracy_threshold = 100.0;
  bool   g_degeneracy_truncate_en = false;
  double g_tikhonov_lambda = 1e-3;
  int    g_degen_trans_only = 0;
  double g_degeneracy_hysteresis = 0.5;
  int    g_degeneracy_enter_frames = 3;
  int    g_degeneracy_exit_frames = 10;
  bool   g_adaptive_param_en = false;
  /// 沿运动方向截断（M.33，默认关 = 原行为）
  bool   g_degen_motion_dir_en = false;
  double g_degen_motion_dir_ratio = 0.15;
  double g_degen_motion_dir_vmin = 0.30;

  /// 法向质量加权（默认关 = 原行为；sigma 是残差参考尺度，单位 m）
  bool   g_normal_weight_en = false;
  double g_normal_sigma = 0.05;

  /// 关键帧光度直接法（方案 C，默认关 = 原行为）
  bool   g_photo_en = false;
  double g_photo_kf_interval = 0.3;
  int    g_photo_stride = 4;
  double g_photo_grad_th = 25.0;
  double g_photo_weight = 0.3;
  double g_photo_huber = 0.3;   // 方向残差量纲：|r|>δ 线性降权
  double g_photo_e_max = 0.8;   // 方向残差量纲：|r|>0.8 ≈ 梯度转向 >53°（内容变化）
  double g_photo_sync_max_dt = 0.12;

  /// 坏帧护栏（默认开启 skip 模式，与 no-de-check 最佳配置一致）
  bool   g_frame_gap_guard_en = true;
  double g_frame_gap_max = 0.2;
  double g_imu_cover_max = 0.03;
  bool   g_adaptive_normal_weight_en = true;
  double g_adaptive_normal_sigma = 0.035;
  double g_adaptive_plane_fit = 0.0;
  double g_adaptive_huber = 0.0;

  /// 细通道（M.27，默认全关 = 原行为）
  bool   g_fine_channel_en = false;
  double g_fine_channel_weight = 100.0;
  int    g_fine_channel_max_points = 150;
  double g_fine_max_dist = 0.5;
  double g_fine_channel_min_gain = 1.5;

  /// M.29 地图哈希尖峰治理（默认开：只改桶数量，不改行为）

  /// M.31 场景自动档（默认关；关时行为完全不变）
  bool   g_auto_scene_en = false;
  double g_auto_scene_window = 120.0;
  double g_auto_scene_cond_thr = 150.0;
  double g_auto_scene_gate = 0.5;
  // 楼梯档 = A 线冠军参数（M.28-2）；走廊档 = B 线量产参数（M.29 §5）
  double g_auto_scene_stair_na = 0.3;
  bool   g_auto_scene_stair_nw = true;
  double g_auto_scene_stair_nw_sigma = 0.035;
  double g_auto_scene_corridor_na = 0.01;
  bool   g_auto_scene_corridor_nw = false;

  /// M.32 在线时延估计（侧车；默认关，关时零计算、零行为变化）
  bool   g_calib_td_en = false;
  double g_calib_td_lambda = 0.995;
  double g_calib_td_cc_gate = 0.01;   // (m/s)²：RMS(c) ≥ 0.1 m/s 才算信息帧
  double g_calib_td_outlier = 0.20;
  int    g_calib_td_lock_win = 300;   // 30 s @10Hz：5 s 窗口太短，会在 40 s 就假锁定
  double g_calib_td_lock_tol = 1.0e-3; // 1 ms：实测该量长期只在 ±1 ms 内游走
  bool   g_calib_td_apply_en = false;
  std::atomic<double> g_lidar_time_offset_extra{0.0};

  /// 实验埋点 / 代码级实验开关（默认全部保持原行为）
  int    g_debug_level = 0;
  double g_debug_feature_length = 1.0;

  bool   g_shadow_en = false;
  double g_shadow_lambda_ref = 1.0e4;
  double g_shadow_w_min = 0.05;
  double g_shadow_alpha = 0.3;
  double g_shadow_max_dw = 0.25;
  int    g_map_rep_mode = 0;
  bool   g_map_clamp_mu = false;
  int    g_map_max_points = 20;
  double g_map_merge_dist = 0.1;
  int    g_hknn_max_group = -1;
  double g_hknn_order_scale = 1.0;

  /// 平面拟合邻域 K（M.35）。默认 8 = 67c0acd 迁入的现行为，保持默认即不改行为。

  /// 实验 C：固定地图 / 冻结地图更新
  bool   g_map_freeze = false;
  string g_map_load_path;
  bool   g_map_load_use_pose = false;
  double g_map_load_pose[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  int    g_guard_max_consecutive = 9;

  /// 断档冻结
  double g_max_imu_dt = 0.05;

  /// 位姿信任域 / LOST
  bool   g_trust_guard_en = true;
  double g_trust_jump_max = 1.0;
  double g_trust_jump_rot_max = 15.0;
  double g_trust_vel_max = 0.0;
  double g_map_novelty_max = 0.0;
  double g_map_novelty_jump_min = 0.10;
  double g_map_novelty_jump_min_rot = 1.0;
  int    g_map_novelty_streak = 2;
  double g_map_novelty_early = 0.0;
  double g_trust_vel_early = 0.0;
  int    g_novelty_early_streak = 2;
  double g_open_guard_max_range = 0.0;
  double g_open_guard_z_span = 0.0;
  double g_trust_corr_max = 0.5;
  double g_trust_corr_rot_max = 10.0;
  bool   g_info_gate_en = false;
  double g_lam_min = 100.0;
  double g_cond_max = 10000.0;

  bool   g_gravity_obs_en = false;
  double g_acc_max = 2.5;
  double g_acc_lpf_tau = 0.08;
  double g_gravity_sigma = 0.5;

  int    g_lost_recover_frames = 5;
  double g_lost_slew_p = 0.10;
  double g_lost_slew_r = 1.0;
  bool   g_lost_map_en = false;
  int    g_lost_min_effect_pts = 100;
  double g_lost_vel_damp = 1.0;
  double g_lost_vel_max = 1.0;
  double g_trust_rot_clamp_deg = 0.0;
  double g_trust_corr_rate_max = 0.0;
  int    g_trust_corr_rate_window = 20;
  double g_trust_corr_coh_min = 0.0;
  double g_trust_corr_rate_lost = 0.0;
  double g_trust_corr_lost_hold_s = 1.0;
  /// 只在该 bag 相对时间之后才允许判 SUSPECT（秒，0 = 不限制）
  double g_trust_suspect_after_s = 0.0;
  /// SUSPECT 持续超过该时长仍未恢复，强制接受 Voxmap 观测并恢复建图（秒，0 = 关闭）
  double g_trust_suspect_max_s = 10.0;
  double g_trust_lost_max_s = 20.0;
  double g_trust_force_accept_max_p = 3.0;
  double g_trust_force_accept_max_r = 20.0;
  double g_map_freeze_after_s = 0.0;
  double g_anchor_delay_commit_s = 0.0;
  double g_anchor_window_s = 40.0;
  /// 可信 Anchor GICP 重定位
  bool   g_anchor_gicp_en = false;
  double g_gicp_min_inlier_ratio = 0.5;
  double g_gicp_max_rmse = 0.30;
  double g_gicp_max_dpos = 2.0;
  double g_gicp_max_drot = 30.0;
  int    g_gicp_fail_max = 10;
  double g_gicp_target_voxel = 0.10;
  double g_gicp_target_radius = 40.0;
  double g_gicp_target_window_s = 10.0;
  double g_gicp_target_keyframe_dt = 1.0;
  int    g_gicp_target_max_pts = 40000;
  int    g_gicp_frame_interval = 10;
  bool   g_gicp_dense_en = true;
  int    g_gicp_source_max_pts = 800;
  int    g_gicp_anchor_body_max_pts = 3000;
  int    g_gicp_handback_frames = 10;
  double g_gicp_handback_corr_p = 0.15;
  double g_gicp_handback_corr_r = 1.5;
  double g_gicp_handback_agree_p = 0.30;
  double g_gicp_handback_agree_r = 5.0;

  /// for dynamic point removal
  bool g_dynamic_removal_enable = false;
  int  g_dynamic_removal_method = 0;
  float g_dynamic_removal_grid_size = 0.2f;
  int   g_dynamic_removal_min_neighbors = 2;
  int   g_dynamic_removal_frame_window = 1;
  int   g_dynamic_removal_raycast_min_hits = 2;
  bool  g_dynamic_removal_isolated_removal = true;

  /// for SC-PGO offline processing output
  bool  g_sc_pgo_enable = false;
  float g_sc_pgo_keyframe_gap = 5.0f;
  float g_sc_pgo_keyframe_deg_gap = 10.0f;

  /// Single-core mode
  bool g_single_core = false;

  /// Fast tf
  bool g_fast_tf = false;

}