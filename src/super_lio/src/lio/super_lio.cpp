
#include "lio/super_lio.h"

#include <sys/resource.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <cmath>


using namespace BASIC;

namespace {

// 高效 R*t 点云变换（避免 pcl::transformPointCloud 的 4x4 矩阵开销）
// 仅变换 x,y,z，直接拷贝 intensity
inline void transformPointCloudRt(const pcl::PointCloud<pcl::PointXYZI>& src,
                                   pcl::PointCloud<pcl::PointXYZI>& dst,
                                   const Eigen::Matrix3f& R,
                                   const Eigen::Vector3f& t) {
  dst.resize(src.size());
  const float* r0 = R.data(); // Eigen column-major: r0=col0, r1=col1, r2=col2
  const float* r1 = r0 + 3;
  const float* r2 = r1 + 3;
  for (size_t i = 0; i < src.size(); ++i) {
    const auto& p = src.points[i];
    auto& q = dst.points[i];
    // Eigen column-major: r0=col0, r1=col1, r2=col2
    // R*p = col0*px + col1*py + col2*pz
    q.x = r0[0]*p.x + r1[0]*p.y + r2[0]*p.z + t[0];
    q.y = r0[1]*p.x + r1[1]*p.y + r2[1]*p.z + t[1];
    q.z = r0[2]*p.x + r1[2]*p.y + r2[2]*p.z + t[2];
    q.intensity = p.intensity;
  }
  dst.header = src.header;
  dst.width = dst.size();
  dst.height = 1;
  dst.is_dense = src.is_dense;
}

template <typename PointT>
size_t removeInvalidPoints(pcl::PointCloud<PointT>& cloud, bool check_sensor_range) {
  size_t write = 0;
  for (const auto& pt : cloud.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
    if (check_sensor_range) {
      const float d2 = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
      if (d2 >= LI2Sup::g_maxrange2) continue;
    } else if (std::max({std::fabs(pt.x), std::fabs(pt.y), std::fabs(pt.z)}) > 1.0e6f) {
      // world 坐标是局部地图坐标；1e6 m 仅用于拦住错误位姿产生的天文数字。
      continue;
    }
    cloud.points[write++] = pt;
  }
  const size_t removed = cloud.size() - write;
  cloud.resize(write);
  cloud.width = static_cast<uint32_t>(write);
  cloud.height = 1;
  cloud.is_dense = false;
  return removed;
}

} // anonymous namespace

namespace LI2Sup{

/// 平面拟合：用 N 个点拟合平面 ax+by+cz+1=0，返回法向量系数 abcd
/// fit_res（可选出参）：参与拟合点的最大绝对残差，
/// 供法向质量加权（g_normal_weight_en）判断平面"脏不脏"。
inline bool calc_plane_coeff(const int N, const std::array<V3, 8>& points, std::array<double, 4>& abcd,
                             double* fit_res = nullptr)
{
  Eigen::Matrix<double, 8, 3> A = Eigen::Matrix<double, 8, 3>::Zero();
  Eigen::Matrix<double, 8, 1> b = Eigen::Matrix<double, 8, 1>::Zero();
  for (int j = 0; j < N; j++) {
    A.row(j) = points[j].cast<double>();
    b(j) = -1.0;
  }
  Eigen::Vector3d normvec =
      A.topLeftCorner(N, 3).colPivHouseholderQr().solve(b.head(N));

  double n = normvec.norm();
  if (n < 1e-6f) return false;

  abcd[3] = 1.0 / n;
  normvec *= abcd[3];
  abcd[0] = normvec[0];
  abcd[1] = normvec[1];
  abcd[2] = normvec[2];

  double max_abs_dist = 0.0;
  for (int i = 0; i < N; ++i) {
    const V3& p = points[i];
    auto dist = abcd[0] * p(0) + abcd[1] * p(1) + abcd[2] * p(2) + abcd[3];
    max_abs_dist = std::max(max_abs_dist, static_cast<double>(std::abs(dist)));
    if (std::abs(dist) > g_plane_fit_threshold) return false;
  }
  if (fit_res) *fit_res = max_abs_dist;
  return true;
}


inline bool compute_error(
  const std::array<double, 4>& abcd, const V3& point, 
  const float length, scalar& error)
{
  error = abcd[0] * point[0] + abcd[1] * point[1] + abcd[2] * point[2] + abcd[3];
  return length > 81 * error * error;
}


/// 初始化：创建 IVox 地图、ESKF 滤波器、加载参数
void SuperLIO::init(){
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, g_ivox_capacity}));
  kf_.reset(new ESKF());
  data_wrapper_->setESKF(kf_);
  
  scan_undistort_full_.reset(new PointCloudType());
  ds_undistort_.reset(new PointCloudType());

  if(g_save_map){
    point_map_.reset(new PointCloudType());
  }
  
  points_world_v3_.reserve(21000);
  abcd_vec_.resize(20000);
  effect_knn_idxs_.resize(20000);
  voxel_grid_fliter_.setLeafSize(g_voxel_fliter_size);

  state_fn_ = &SuperLIO::stateWaitKFInit;

  output_running_ = true;
  output_thread_ = std::thread(&SuperLIO::OutputThread, this);

  // 全量点异步去畸变/变换线程（dense 话题 + pcd），总是启动
  dense_running_ = true;
  dense_thread_ = std::thread(&SuperLIO::DenseThread, this);

  if(g_save_map){
    namespace fs = std::filesystem;
    
    std::string save_map_dir = g_save_map_dir;
    if (!save_map_dir.empty() && save_map_dir[0] != '/') {
      save_map_dir = g_root_dir + save_map_dir;
    }
    
    std::string pcd_folder = save_map_dir + "/PCD";
    
    if(fs::exists(pcd_folder)){
      int deleted_count = 0;
      for(const auto& entry : fs::directory_iterator(pcd_folder)){
        std::string filename = entry.path().filename().string();
        // Match original PCD fragments: {prefix}scans_*.pcd  and filtered fragments: filtered_{prefix}scans_*.pcd
        bool is_scan_pcd = (entry.path().extension() == ".pcd" &&
                           (filename.find(g_pcd_prefix + "scans_") != std::string::npos ||
                            filename.find("filtered_" + g_pcd_prefix + "scans_") != std::string::npos));
        if(is_scan_pcd){
          try{
            fs::remove(entry.path());
            deleted_count++;
            // 启动清理时可能删除上千个历史分片，逐文件打印会刷屏，末尾已有汇总
          } catch(const std::exception& e){
            LOG(WARNING) << RED << " ---> Failed to delete " << filename 
                        << ": " << e.what() << RESET;
          }
        }
        if(entry.path().extension() == ".txt" &&
           filename.find(g_pcd_prefix + "scans_") != std::string::npos){
          try{
            fs::remove(entry.path());
            deleted_count++;
            // 启动清理时可能删除上千个历史位姿文件，逐文件打印会刷屏，末尾已有汇总
          } catch(const std::exception& e){
            LOG(WARNING) << RED << " ---> Failed to delete " << filename 
                        << ": " << e.what() << RESET;
          }
        }
      }
      if(deleted_count > 0){
        LOG(INFO) << YELLOW << " ---> Deleted " << deleted_count 
                  << " old PCD fragments with prefix '" << g_pcd_prefix << "'" << RESET;
      }
    }
    
    save_running_ = true;
    save_thread_ = std::thread(&SuperLIO::SaveThread, this);

    // SC-PGO offline output init
    if(g_sc_pgo_enable){
      std::string scans_dir = save_map_dir + "/Scans";
      
      // Clean old Scans directory
      if(fs::exists(scans_dir)){
        for(const auto& entry : fs::directory_iterator(scans_dir)){
          try{
            fs::remove(entry.path());
          } catch(const std::exception& e){
            LOG(WARNING) << RED << " ---> Failed to delete old SC-PGO file: " 
                        << entry.path().filename().string() << " : " << e.what() << RESET;
          }
        }
      } else {
        fs::create_directories(scans_dir);
      }
      
      // Open odom_poses.txt (truncate)
      sc_pgo_odom_file_.open(save_map_dir + "/odom_poses.txt", std::ios::out | std::ios::trunc);
      if(!sc_pgo_odom_file_.is_open()){
        LOG(WARNING) << RED << " ---> Failed to open odom_poses.txt for SC-PGO output" << RESET;
      }
      
      sc_pgo_index_ = 0;
      sc_pgo_first_ = true;
      
      LOG(INFO) << GREEN << " ---> [SC-PGO] Output enabled, saving to " 
                << scans_dir << RESET;
    }
  }

  if (g_single_core) {
    LOG(INFO) << YELLOW << " ---> [SuperLIO]: Single-core mode" << RESET;
  }

  LOG(INFO) << GREEN << " ---> [SuperLIO]: initialized." << RESET;
}

SuperLIO::~SuperLIO(){
  output_running_ = false;
  output_cv_.notify_all();
  if(output_thread_.joinable()){
    output_thread_.join();
  }

  save_running_ = false;
  save_cv_.notify_all();
  if(save_thread_.joinable()){
    save_thread_.join();
  }

  dense_running_ = false;
  dense_cv_.notify_all();
  if(dense_thread_.joinable()){
    dense_thread_.join();
  }
}


void SuperLIO::stateWaitKFInit()
{
  // downsample_only mode: skip KF and map initialization
  if(g_downsample_only){
    kf_->init_ = true;
    state_fn_ = &SuperLIO::stateProcess;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: Downsample-only mode, skip KF and map init" << RESET;
    return;
  }
  
  if (kf_init()) {
    state_fn_ = &SuperLIO::stateWaitMapInit;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: KF init done" << RESET;
  }
}

void SuperLIO::stateWaitMapInit()
{
  // downsample_only mode should not reach here, but add check for safety
  if(g_downsample_only){
    kf_->init_ = true;
    state_fn_ = &SuperLIO::stateProcess;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: Downsample-only mode, skip map init" << RESET;
    return;
  }
  
  if(g_lio_only_undistort){
    kf_->init_ = true;
    state_fn_ = &SuperLIO::stateProcess;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: Undistort-only mode, skip map init" << RESET;
    return;
  }
  if (map_init()) {
    kf_->init_ = true;
    state_fn_ = &SuperLIO::stateProcess;
    LOG(INFO) << GREEN << " ---> [SuperLIO]: Map init done" << RESET;
  }
}

/// 主处理流程：状态机驱动，依次执行 IMU 传播→去畸变→观测→更新地图→输出
void SuperLIO::process(){
  if(paused_.load()){
    return;
  }

  if(!data_wrapper_->sync_measure(measures_)){
    return;
  }
  current_lidar_frame_ = measures_.lidar.frame_id;
  (this->*state_fn_)();
}


bool SuperLIO::kf_init(){
  static int imu_cout = 0;
  static V3 mean_gyro = V3::Zero();
  static V3 mean_acce = V3::Zero();

  for(auto& imu: measures_.imu){
    imu_cout ++;
    mean_gyro += (imu.gyr - mean_gyro) / imu_cout;
    mean_acce += (imu.acc - mean_acce) / imu_cout;
  }

  /// 100 Hz for 1 second.
  if(imu_cout < 50){
    return false;
  }

  V3 gravity = - mean_acce * g_gravity_norm / mean_acce.norm();
  V3 ref_gravity;
  switch(g_ref_gravity_axis) {
    case 0:  ref_gravity = V3(g_gravity_norm, 0, 0); break;   // +X
    case 1:  ref_gravity = V3(0, g_gravity_norm, 0); break;   // +Y
    case 2:  
    default: ref_gravity = V3(0, 0, -g_gravity_norm); break;  // -Z (default)
  }
  M3 init_rot = Quat::FromTwoVectors(gravity, ref_gravity).toRotationMatrix();
  V3 n = init_rot.col(0);
  double yaw = atan2(n(1), n(0));

  LOG(INFO) << GREEN << " ---> [SuperLIO]: Gravity Alignment Results:" << RESET;
  LOG(INFO) << GREEN << "      Mean Acceleration: [" << mean_acce.transpose() << "]" << RESET;
  LOG(INFO) << GREEN << "      Gravity Norm: " << g_gravity_norm << RESET;
  LOG(INFO) << GREEN << "      Measured Gravity: [" << gravity.transpose() << "]" << RESET;
  LOG(INFO) << GREEN << "      Reference Gravity: [" << ref_gravity.transpose() << "]" << RESET;
  LOG(INFO) << GREEN << "      Yaw Angle: " << yaw * 180.0 / M_PI << " degrees" << RESET;
  LOG(INFO) << GREEN << "      IMU Scale: " << g_gravity_norm / mean_acce.norm() << RESET;

  M3 R_yaw_inv = Eigen::AngleAxis<scalar>(-yaw, V3::UnitZ()).toRotationMatrix(); 

  // Gravity-aligned initial orientation (pure imu/lidar → world, no odom_robo offset).
  // odom_robo only affects robot odom output (lio/robo/odom), not imu frame.
  M3 rot = R_yaw_inv * init_rot;

  ESKF::Options options;
  options.gyro_var_ = g_imu_ng;
  options.acce_var_ = g_imu_na;
  options.bias_gyro_var_ = g_imu_nbg;
  options.bias_acce_var_ = g_imu_nba;
  options.num_iterations_ = g_kf_max_iterations;
  options.quit_eps_ = g_kf_quit_eps;

  float imu_scale = g_gravity_norm / mean_acce.norm();
  kf_->SetInitialConditions(options, mean_gyro, V3::Zero(), imu_scale, ref_gravity);
  auto state = kf_->GetSysState();
  state.R = SO3(rot);
  state.p = V3::Zero();             // World origin at initial imu/lidar position.
  state.timestamp = measures_.imu.back().secs;
  kf_->SetX(state);
  sys_init_pose_ = kf_->GetSE3();
  // SetInitialConditions 会把 P_ 重置为先验（ESKF.cpp:58-59）并把世界原点设在当前
  // imu/lidar 位置 —— 对下游而言 odom 世界系刚刚被重建，必须声明重置
  if(data_wrapper_){ data_wrapper_->notifyOdomReset("kf_init: filter re-initialized"); }
  return true;
}


bool SuperLIO::map_init(){
  frame_num_++;

  std::size_t ptsize = measures_.lidar.pc->size();
  points_world_v3_.resize(ptsize);

  const SE3 transform = sys_init_pose_;

  for (size_t idx = 0; idx < ptsize; ++idx) {
    auto& point_pcl = measures_.lidar.pc->points[idx];
    V3 point_body(point_pcl.x, point_pcl.y, point_pcl.z);
    points_world_v3_[idx] = transform * point_body;
  }

  ivox_->insert(points_world_v3_);
  kf_->SetLastObsTime(measures_.lidar.end_time);

  // 20 Hz for 1.0 seconds. Integral coverage area > 70%
  if(frame_num_ > 3){
    g_flg_map_init = false;
    return true;
  }
  return false;
}


/// 核心处理：IMU 前向传播 + 点云去畸变 + ESKF 观测更新
void SuperLIO::stateProcess(){
  frame_num_++;

  // downsample_only mode: no deskew, no ESKF, no delta correction
  if(g_downsample_only){
    if(g_time_eva){
      time_record_.Evaluate([this]() { DownSampleOnly(); }, "[DownSampleOnly]");
    }else{
      DownSampleOnly();
    }
    PublishBodyCloud();   // immediate body publish (low latency)
    Output();              // world cloud via queue
    caceSCPGOData();
    last_ok_frame_wall_ = std::chrono::steady_clock::now();   // 看门狗心跳
    return;
  }

  // 本帧与上一帧的雷达 end_time 间隔：护栏、断档告警、信任域共用。
  // 必须在 Propagation_Undistort 之前算（它依赖上一帧的 end_time）。
  cur_lidar_gap_ = (last_lidar_end_time_ < 0.0)
      ? 0.0 : (measures_.lidar.end_time - last_lidar_end_time_);

  // Normal & lio_only_undistort: both run deskew + ESKF observation,
  // so delta correction applies to both.
  // Body cloud emitted immediately after deskew (before ESKF) for minimal latency.
  if(g_time_eva){
    time_record_.Evaluate([this](){Propagation_Undistort();},  "[Undistort]");
    time_record_.Evaluate([this]() { PublishBodyCloud(); },    "[PublishBody]");
    time_record_.Evaluate([this]() { DownSample(); },          "[DownSample]");
  }else{
    Propagation_Undistort();
    PublishBodyCloud();   // immediate, pre-ESKF (minimum latency)
    DownSample();
  }

  // ===== 坏帧护栏 =====
  // 丢帧/IMU 欠载的帧，其去畸变点云是坏的（实测一帧 100 ms 只有 55 ms IMU 覆盖，
  // 配准一次跳变 1~3.7 m 且不恢复）。这类帧不参与配准与建图，只让 IMU 预测推进。
  // 安全阀：连续跳过 g_guard_max_consecutive 帧后强制放行一帧，避免雷达频率低于
  // 阈值时永久跳过、退化成纯 IMU 积分。
  bool frame_trusted = true;
  if(g_frame_gap_guard_en){
    const double gap = cur_lidar_gap_;
    const double imu_head_gap = measures_.imu.empty()
        ? 1e9 : (measures_.imu.front().secs - measures_.lidar.start_time);
    if(gap > g_frame_gap_max || imu_head_gap > g_imu_cover_max){
      frame_trusted = false;
      ++guard_consec_skip_;
      ++guard_skip_total_;
      if(g_guard_max_consecutive > 0 && guard_consec_skip_ >= g_guard_max_consecutive){
        // 安全阀触发：强制放行，并清零计数（下一次仍从 0 开始累计）
        frame_trusted = true;
        guard_consec_skip_ = 0;
        LOG(WARNING) << "[Guard] safety valve: forced pass after "
                     << g_guard_max_consecutive << " consecutive skips, total_skipped="
                     << guard_skip_total_;
      }
      if(frame_num_ - guard_last_log_frame_ > 20){
        LOG(WARNING) << "[Guard] skip untrusted frame: lidar_gap=" << gap * 1000.0
                     << " ms, imu_head_gap=" << imu_head_gap * 1000.0
                     << " ms, consec=" << guard_consec_skip_
                     << ", total_skipped=" << guard_skip_total_;
        guard_last_log_frame_ = frame_num_;
      }
    }else{
      guard_consec_skip_ = 0;
    }
  }
  last_lidar_end_time_ = measures_.lidar.end_time;

  // 真实链路中断的指纹（正常丢一帧不会超过阈值），限频 5s 一条
  if(cur_lidar_gap_ > g_frame_gap_max){
    const auto now = std::chrono::steady_clock::now();
    if(std::chrono::duration<double>(now - last_gap_log_wall_).count() > 5.0){
      last_gap_log_wall_ = now;
      LOG(WARNING) << "[Gap] 雷达帧间隔 " << cur_lidar_gap_ * 1000.0 << " ms（> "
                   << g_frame_gap_max * 1000.0 << " ms），链路疑似中断，断档段不做积分";
    }
  }

  if(frame_trusted){
    // 保存 IMU 先验：信任域否决时据此回滚，撤销本次激光修正
    const SysState      sys_pred = kf_->GetSysState();
    const ESKF::COV     cov_pred = kf_->GetCov();

    if(g_time_eva){
      time_record_.Evaluate([this]() { Observe(); },             "[Observe]");
    }else{
      Observe();
    }

    checkPoseTrust(sys_pred, cov_pred);

    if(g_time_eva){
      time_record_.Evaluate([this]() { ApplyDeltaCorrection(); },"[DeltaCorrect]");
      if(!lost_ || g_lost_map_en){
        time_record_.Evaluate([this]() { UpdateMap(); },         "[UpdateMap]");
      }
    }else{
      ApplyDeltaCorrection();
      if(!lost_ || g_lost_map_en){
        UpdateMap();
      }
    }
    Output();                // world cloud via queue (high precision)
    enqueueDense();          // 全量点异步去畸变/变换（错峰，dense 话题 + pcd 来源）
    last_ok_frame_wall_ = std::chrono::steady_clock::now();   // 看门狗心跳
  }
  caceSCPGOData();
}

void SuperLIO::SaveThread(){
  while(save_running_){
    SaveData data;
    {
      std::unique_lock<std::mutex> lock(save_mutex_);
      save_cv_.wait(lock, [this]{
        return !save_queue_.empty() || !save_running_;
      });
      
      if(!save_running_ && save_queue_.empty()){
        break;
      }
      
      if(save_queue_.empty()){
        continue;
      }
      
      data = std::move(save_queue_.front());
      save_queue_.pop();
      save_cv_.notify_one();
    }
    
    if(data.cloud_to_save && !data.cloud_to_save->empty()){
      std::string save_map_dir = g_save_map_dir;
      if (!save_map_dir.empty() && save_map_dir[0] != '/') {
        save_map_dir = g_root_dir + save_map_dir;
      }
      std::string map_name(std::string(save_map_dir + "/PCD/" + g_pcd_prefix + "scans_") + std::to_string(data.pcd_index) +
                                 std::string(".pcd"));
      // 分片保存是逐帧触发的，逐条打印会刷屏；限频 5s 一条并汇总被压制的条数
      static auto last_save_log = std::chrono::steady_clock::time_point{};
      static int suppressed_save_logs = 0;
      const auto now_log = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(now_log - last_save_log).count() >= 5.0) {
        LOG(INFO) << GREEN << " ---> current scan saved to /PCD/" << g_pcd_prefix << "scans_" << data.pcd_index 
                  << "  size:  " << data.cloud_to_save->size()
                  << (suppressed_save_logs > 0 ? " (期间抑制 " + std::to_string(suppressed_save_logs) + " 条)" : "")
                  << RESET;
        last_save_log = now_log;
        suppressed_save_logs = 0;
      } else {
        ++suppressed_save_logs;
      }
      pcl::io::savePCDFileBinary(map_name, *data.cloud_to_save);
      
      std::string odom_name(std::string(save_map_dir + "/PCD/" + g_pcd_prefix + "scans_") + std::to_string(data.pcd_index) +
                                 std::string(".txt"));
      std::ofstream odom_file(odom_name);
      if(odom_file.is_open()){
        odom_file << std::fixed << std::setprecision(6);
        odom_file << data.timestamp << " "
                  << data.position.x() << " " << data.position.y() << " " << data.position.z() << " "
                  << data.orientation.x() << " " << data.orientation.y() << " " 
                  << data.orientation.z() << " " << data.orientation.w() << std::endl;
        odom_file.close();
      }
    }
  }
}


void SuperLIO::caceSCPGOData(){
  if(!g_sc_pgo_enable) return;
  if(!g_save_map) return;
  
  auto state = kf_->GetNavState();
  BASIC::SE3 current_pose(state.R.R_, state.p);

  // Initialize first pose
  if(sc_pgo_first_){
    sc_pgo_pose_prev_ = current_pose;
    sc_pgo_trans_accum_ = 0.0f;
    sc_pgo_rot_accum_ = 0.0f;
    sc_pgo_first_ = false;

    // Save first frame always as keyframe
    std::string save_map_dir = g_save_map_dir;
    if (!save_map_dir.empty() && save_map_dir[0] != '/') {
      save_map_dir = g_root_dir + save_map_dir;
    }

    // Save body-frame scan
    if(scan_undistort_full_ && !scan_undistort_full_->empty()){
      std::stringstream ss;
      ss << std::setw(6) << std::setfill('0') << sc_pgo_index_;
      std::string pcd_path = save_map_dir + "/Scans/" + ss.str() + ".pcd";
      pcl::io::savePCDFileBinary(pcd_path, *scan_undistort_full_);
      sc_pgo_index_++;
    }

    // Write KITTI-format pose
    if(sc_pgo_odom_file_.is_open()){
      Eigen::Matrix3f R = state.R.R_.cast<float>();
      Eigen::Vector3f t = state.p.cast<float>();
      sc_pgo_odom_file_ << std::fixed << std::setprecision(6)
                        << R(0,0) << " " << R(0,1) << " " << R(0,2) << " " << t(0) << " "
                        << R(1,0) << " " << R(1,1) << " " << R(1,2) << " " << t(1) << " "
                        << R(2,0) << " " << R(2,1) << " " << R(2,2) << " " << t(2) << "\n";
      sc_pgo_odom_file_.flush();
    }
    return;
  }

  // Compute delta from previous keyframe pose (absolute difference)
  BASIC::SE3 delta = sc_pgo_pose_prev_.inverse() * current_pose;
  V3 trans = delta.t();
  float dx = std::abs(trans(0));
  float dy = std::abs(trans(1));
  float dz = std::abs(trans(2));
  float dtrans = std::sqrt(dx*dx + dy*dy + dz*dz);

  // Extract rotation angle via angle-axis representation
  Eigen::Matrix3f R = delta.R_.cast<float>();
  float angle_rad = Eigen::AngleAxisf(R).angle();

  float kf_rad_gap = g_sc_pgo_keyframe_deg_gap * M_PI / 180.0f;

  // Use absolute difference directly (not accumulated)
  if(dtrans > g_sc_pgo_keyframe_gap || angle_rad > kf_rad_gap){
    sc_pgo_pose_prev_ = current_pose;

    std::string save_map_dir = g_save_map_dir;
    if (!save_map_dir.empty() && save_map_dir[0] != '/') {
      save_map_dir = g_root_dir + save_map_dir;
    }

    // Save body-frame undistorted scan
    if(scan_undistort_full_ && !scan_undistort_full_->empty()){
      std::stringstream ss;
      ss << std::setw(6) << std::setfill('0') << sc_pgo_index_;
      std::string pcd_path = save_map_dir + "/Scans/" + ss.str() + ".pcd";
      pcl::io::savePCDFileBinary(pcd_path, *scan_undistort_full_);
      sc_pgo_index_++;
    }

    // Append KITTI-format pose
    if(sc_pgo_odom_file_.is_open()){
      Eigen::Matrix3f Rm = state.R.R_.cast<float>();
      Eigen::Vector3f tm = state.p.cast<float>();
      sc_pgo_odom_file_ << std::fixed << std::setprecision(6)
                        << Rm(0,0) << " " << Rm(0,1) << " " << Rm(0,2) << " " << tm(0) << " "
                        << Rm(1,0) << " " << Rm(1,1) << " " << Rm(1,2) << " " << tm(1) << " "
                        << Rm(2,0) << " " << Rm(2,1) << " " << Rm(2,2) << " " << tm(2) << "\n";
      sc_pgo_odom_file_.flush();
    }
  }
}


/// 把当前帧的全量点 + IMU 轨迹 + 配准位姿投递到异步 dense 队列（配准后调用）。
/// 全量去畸变/变换在 DenseThread 错峰执行，不阻塞实时配准链路。
void SuperLIO::enqueueDense(){
  if(!data_wrapper_) return;
  if(!measures_.lidar.pc_full || measures_.lidar.pc_full->empty()) return;
  if(propagate_states_.size() < 2) return;   // 无 IMU 区间，去畸变无意义

  DenseData data;
  data.pc_full = measures_.lidar.pc_full;    // shared_ptr 共享，避免 2 万点深拷贝
  data.propagate_states = propagate_states_; // 值拷贝（主线程下一帧会覆盖）
  data.imu_gyr.reserve(measures_.imu.size());
  {
    const V3 bg = kf_->GetSysState().bg;  // 陀螺零偏须与 omega_d 一致（实测约 4e-3 rad/s）
    for (auto &imu : measures_.imu) {
      data.imu_gyr.emplace_back(imu.gyr - bg);
    }
  }
  data.start_time = measures_.lidar.start_time;
  data.timestamp = kf_->GetNavState().timestamp;
  data.T_pred = T_predicted_end_;
  data.T_corrected = kf_->GetSE3();          // 配准后位姿

  {
    std::lock_guard<std::mutex> lock(dense_mutex_);
    if(dense_queue_.size() > 3) dense_queue_.pop();   // 有界，丢最旧
    dense_queue_.push(std::move(data));
  }
  dense_cv_.notify_one();
}


/// 异步全量点处理线程：去畸变 -> delta 修正 -> 发布 body_dense -> world 变换仅供 pcd 累积。
void SuperLIO::DenseThread(){
  int scan_wait_num = 0;
  bool rm_PCD_dir = false;
  while(dense_running_){
    DenseData data;
    {
      std::unique_lock<std::mutex> lock(dense_mutex_);
      dense_cv_.wait(lock, [this]{
        return (!dense_queue_.empty() && !dense_paused_) || !dense_running_;
      });
      if(!dense_running_) break;                  // 退出：无论队列是否残留
      if(dense_queue_.empty() || dense_paused_) continue;
      data = std::move(dense_queue_.front());
      dense_queue_.pop();
      dense_busy_ = true;                         // 帧处理中（供存图前静默屏障判定）
    }

    if(!data.pc_full || data.pc_full->empty()){
      {
        std::lock_guard<std::mutex> lock(dense_mutex_);
        dense_busy_ = false;
      }
      dense_cv_.notify_all();
      continue;
    }

    // 1. 全量去畸变（用预测位姿，异步执行，不阻塞实时链路）
    CloudPtr dense_body(new PointCloudType());
    undistortCloud(data.pc_full, data.propagate_states, data.imu_gyr,
                   data.start_time, data.T_pred, dense_body);

    // 2. delta correction：T_corrected vs T_pred 的修正应用到全量 body 点
    const M3 dR = data.T_corrected.R_.transpose() * data.T_pred.R_;
    const V3 dp = data.T_corrected.R_.transpose() * (data.T_pred.t_ - data.T_corrected.t_);
    for (auto& pt : dense_body->points) {
      const float px = pt.x, py = pt.y, pz = pt.z;
      pt.x = dR(0,0)*px + dR(0,1)*py + dR(0,2)*pz + dp[0];
      pt.y = dR(1,0)*px + dR(1,1)*py + dR(1,2)*pz + dp[1];
      pt.z = dR(2,0)*px + dR(2,1)*py + dR(2,2)*pz + dp[2];
    }

    // 3. delta 修正后再次剔除非法/超量程点，避免错误外推污染发布与地图。
    removeInvalidPoints(*dense_body, true);

    // 4. 发布 cloud_body_dense（机体系全量）
    data_wrapper_->pub_cloud_body_dense(dense_body, data.timestamp);

    // 4. 变换到 world（全量）——仅供 PCD 落盘，world 系全量不再对外发布话题
    CloudPtr dense_world(new PointCloudType());
    if(g_save_map){
      transformPointCloudRt(*dense_body, *dense_world, data.T_corrected.R_, data.T_corrected.t_);
      removeInvalidPoints(*dense_world, false);
    }

    // 5. pcd 累积 + 保存（world 系全量点作为 pcd 来源）
    if(g_save_map && !dense_world->empty()){
      if(!rm_PCD_dir){
        rm_PCD_dir = true;
        std::string save_map_dir = g_save_map_dir;
        if(!save_map_dir.empty() && save_map_dir[0] != '/') {
          save_map_dir = g_root_dir + save_map_dir;
        }
        std::string cmd = "rm -rf " + save_map_dir + "/PCD";
        [[maybe_unused]] int res = system(cmd.c_str());
        cmd = "mkdir -p " + save_map_dir + "/PCD";
        res = system(cmd.c_str());
      }
      // point_map_ / pcd_index_ 与 saveMap() 并发访问，统一由 map_mutex_ 保护
      SaveData save_data;
      bool do_save = false;
      {
        std::lock_guard<std::mutex> lock(map_mutex_);
        *point_map_ += *dense_world;
        scan_wait_num++;
        if(g_pcd_save_interval < 0){
          scan_wait_num = 0;
        } else if(point_map_->size() > 0 && scan_wait_num >= g_pcd_save_interval){
          pcd_index_++;
          save_data.cloud_to_save.reset(new PointCloudType(*point_map_));
          save_data.pcd_index = pcd_index_;
          save_data.timestamp = data.timestamp;
          save_data.position = data.T_corrected.t_;
          save_data.orientation = BASIC::Quat(data.T_corrected.R_);
          point_map_->clear();
          scan_wait_num = 0;
          do_save = true;
        }
      }
      if(do_save){
        {
          std::lock_guard<std::mutex> lock(save_mutex_);
          if(save_queue_.size() > 3){
            save_queue_.pop();
          }
          save_queue_.push(std::move(save_data));
        }
        save_cv_.notify_one();
      }
    }

    // 本帧处理完毕：清除 busy 并唤醒可能在等待静默的 pauseProcessing()
    {
      std::lock_guard<std::mutex> lock(dense_mutex_);
      dense_busy_ = false;
    }
    dense_cv_.notify_all();
  }
}


void SuperLIO::ProcessCaceMap(const std::string& output_name, bool filtered){
  namespace fs = std::filesystem;

  std::string save_map_dir = g_save_map_dir;
  if (!save_map_dir.empty() && save_map_dir[0] != '/') {
    save_map_dir = g_root_dir + save_map_dir;
  }

  std::string pcd_folder = save_map_dir + "/PCD";

  // When filtered is true, merge filtered_ files; otherwise merge original scans_
  std::string scan_prefix = filtered ?
      ("filtered_" + g_pcd_prefix + "scans_") : (g_pcd_prefix + "scans_");

  std::string output_map_name = save_map_dir + "/" + output_name;

  // Collect and sort matching PCD files
  // Prefix match, not substring: "scans_" must not pick up "filtered_scans_*",
  // otherwise the unfiltered backup would contain every fragment twice.
  std::vector<std::string> pcd_files;
  for (const auto& entry : fs::directory_iterator(pcd_folder)) {
    if (entry.path().extension() == ".pcd" &&
        entry.path().filename().string().find(scan_prefix) == 0) {
      pcd_files.push_back(entry.path().string());
    }
  }
  // Merge is order-independent, so plain string order is fine here.
  std::sort(pcd_files.begin(), pcd_files.end());

  if (pcd_files.empty()) {
    LOG(WARNING) << RED << " ---> No matching PCD fragments found with prefix '" << scan_prefix << "'" << RESET;
    return;
  }

  LOG(INFO) << YELLOW << " ---> Merging " << pcd_files.size() << " PCD fragments in: " << pcd_folder << RESET;

  if (!g_if_filter) {
    // Streaming binary merge: read header to count total points, then concatenate binary data
    // This avoids loading all point clouds into memory at once
    LOG(INFO) << YELLOW << " ---> Streaming merge (no downsample) ..." << RESET;

    // Step 1: Count total points and extract header template from first file
    size_t total_points = 0;
    std::string header_template;
    bool first = true;

    for (const auto& file : pcd_files) {
      pcl::PCLPointCloud2 cloud2;
      pcl::PCDReader reader;
      if (reader.readHeader(file, cloud2) == 0) {
        total_points += cloud2.width * cloud2.height;
        if (first) {
          // Read the ASCII header from the first file to use as template
          std::ifstream ifs(file, std::ios::binary);
          std::string line;
          while (std::getline(ifs, line)) {
            header_template += line + "\n";
            if (line.find("DATA") == 0) break;
          }
          first = false;
        }
      } else {
        LOG(WARNING) << RED << " ---> Failed to read header: " << file << RESET;
      }
    }

    if (total_points == 0) {
      LOG(WARNING) << RED << " ---> No points to merge" << RESET;
      return;
    }

    // Step 2: Write output file header with correct total point count
    std::string updated_header;
    std::istringstream header_stream(header_template);
    std::string line;
    while (std::getline(header_stream, line)) {
      if (line.find("POINTS ") == 0) {
        updated_header += "POINTS " + std::to_string(total_points) + "\n";
      } else if (line.find("WIDTH ") == 0) {
        updated_header += "WIDTH " + std::to_string(total_points) + "\n";
      } else {
        updated_header += line + "\n";
      }
    }

    std::ofstream ofs(output_map_name, std::ios::binary);
    if (!ofs.is_open()) {
      LOG(ERROR) << RED << " ---> Failed to open output file: " << output_map_name << RESET;
      return;
    }
    ofs << updated_header;

    // Step 3: Append binary data from each file without loading entire cloud into memory
    for (const auto& file : pcd_files) {
      std::ifstream ifs(file, std::ios::binary);
      if (!ifs.is_open()) {
        LOG(WARNING) << RED << " ---> Failed to open: " << file << RESET;
        continue;
      }

      // Seek to end of header ("DATA binary\n" or "DATA ascii\n")
      std::string data_line;
      while (std::getline(ifs, data_line)) {
        if (data_line.find("DATA") == 0) break;
      }
      size_t data_offset = static_cast<size_t>(ifs.tellg());

      // Get binary data size
      ifs.seekg(0, std::ios::end);
      size_t file_size = static_cast<size_t>(ifs.tellg());
      if (file_size <= data_offset) continue;

      size_t binary_size = file_size - data_offset;

      // Read and write binary data in chunks
      ifs.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
      const size_t chunk_size = 1024 * 1024; // 1MB chunks
      std::vector<char> buffer(chunk_size);
      size_t remaining = binary_size;
      while (remaining > 0) {
        size_t to_read = std::min(chunk_size, remaining);
        ifs.read(buffer.data(), to_read);
        ofs.write(buffer.data(), to_read);
        remaining -= to_read;
      }
    }
    ofs.close();

    LOG(INFO) << GREEN << " ---> Streaming merge done: " << total_points << " points" << RESET;
  } else {
    // With downsample: load one-by-one into merged_map (voxel grid needs all points)
    LOG(INFO) << YELLOW << " ---> Merge with downsampling ..." << RESET;

    PointCloudType::Ptr merged_map(new PointCloudType());
    int count = 0;
    for (const auto& file : pcd_files) {
      PointCloudType::Ptr tmp_cloud(new PointCloudType());
      if (pcl::io::loadPCDFile<PointType>(file, *tmp_cloud) == 0) {
        *merged_map += *tmp_cloud;
        count++;
      } else {
        LOG(WARNING) << RED << " ---> Failed to load: " << file << RESET;
      }
    }

    LOG(INFO) << YELLOW << " ---> Total merged fragments: " << count << RESET;

    PointCloudType filtered_map;
    pcl::VoxelGrid<PointType> voxel_filter;
    voxel_filter.setLeafSize(g_map_ds_size, g_map_ds_size, g_map_ds_size);
    voxel_filter.setInputCloud(merged_map);
    voxel_filter.filter(filtered_map);

    if (filtered_map.size() > 0) {
      filtered_map.width = filtered_map.size();
      filtered_map.height = 1;
      filtered_map.is_dense = false;
    }
    pcl::io::savePCDFileBinary(output_map_name, filtered_map);
    LOG(INFO) << GREEN << " ---> Final map size: " << filtered_map.size() << RESET;
  }

  LOG(INFO) << GREEN << " ---> Final map saved to: " << output_map_name << RESET;
}


void SuperLIO::saveMap(){
  namespace fs = std::filesystem;
  if(!g_save_map) return;
  if(g_pcd_save_interval > 0){
    LOG(INFO) << YELLOW << " ---> Saving last cace ... " << RESET;
    SaveData save_data;
    bool do_save = false;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (point_map_->size() > 0) {
        pcd_index_++;
        
        auto state = kf_->GetNavState();
        save_data.cloud_to_save.reset(new PointCloudType(*point_map_));
        save_data.pcd_index = pcd_index_;
        save_data.timestamp = state.timestamp;
        save_data.position = state.p.cast<float>();
        save_data.orientation = BASIC::Quat(state.R.R_.cast<float>());
        
        point_map_->clear();
        do_save = true;
      }
    }
    if(do_save){
      {
        std::lock_guard<std::mutex> lock(save_mutex_);
        save_queue_.push(std::move(save_data));
      }
      save_cv_.notify_one();
    }
    
    {
      // 有界等待：SaveThread 若卡在磁盘/IO 上，这里绝不能无限等 —— 调用方
      // (/map_save) 持有 paused_=true，无限等会直接锁死整条实时链路。
      std::unique_lock<std::mutex> lock(save_mutex_);
      const bool drained = save_cv_.wait_for(lock, std::chrono::seconds(60), [this]{
        return save_queue_.empty();
      });
      if(!drained){
        LOG(WARNING) << YELLOW << " ---> [map_save] 等待 PCD 落盘超时 60s，剩余 "
                     << save_queue_.size() << " 个片段（继续后续流程）" << RESET;
      }
    }
    
    LOG(INFO) << GREEN << " ---> Save last cace success. " << RESET;

    // Step 1: Run dynamic point removal on scans_*.pcd -> filtered_scans_*.pcd
    bool dyn_ok = true;
    if(g_dynamic_removal_enable){
      LOG(INFO) << YELLOW << " ---> Running dynamic point removal (per-frame mode) ... " << RESET;
      std::string save_map_dir = g_save_map_dir;
      if (!save_map_dir.empty() && save_map_dir[0] != '/') {
        save_map_dir = g_root_dir + save_map_dir;
      }
      std::string pcd_folder = save_map_dir + "/PCD";
      
      std::stringstream cmd;
      // timeout 兜底：dynamic_remove_node 是独立进程，异常时可能永不退出；
      // 而它是在 /map_save 回调里同步执行的（此时 paused_=true），卡住就等于
      // 整条实时链路被永久冻结，因此必须给进程级超时。
      cmd << "timeout 600 taskset -c 0,1,2,3,4,5,6 ros2 run super_lio dynamic_remove_node"
          << " --input_dir " << pcd_folder
          << " --output_dir " << pcd_folder
          << " --grid_size " << g_dynamic_removal_grid_size
          << " --min_neighbors " << g_dynamic_removal_min_neighbors
          << " --method " << g_dynamic_removal_method;
      
      if(!g_pcd_prefix.empty()) {
        cmd << " --scans_prefix " << g_pcd_prefix;
      }
      
      if(g_dynamic_removal_method == 0) {
        cmd << " --frame_window " << g_dynamic_removal_frame_window;
      } else {
        cmd << " --raycast_min_hits " << g_dynamic_removal_raycast_min_hits;
      }
      
      if(!g_dynamic_removal_isolated_removal) {
        cmd << " --disable_isolated";
      }
      
      if(g_single_core) {
        cmd << " --single_core";
      }
      
      LOG(INFO) << YELLOW << " ---> Executing: " << cmd.str() << RESET;
      int ret = system(cmd.str().c_str());
      if(ret == 0) {
        LOG(INFO) << GREEN << " ---> Dynamic point removal success. Filtered PCDs saved to: " << pcd_folder << RESET;
      } else {
        dyn_ok = false;
        LOG(WARNING) << RED << " ---> Dynamic point removal failed with code: " << ret
                     << "（超时 600s 被杀时退出码为 124），回退为直接合并原始扫描" << RESET;
      }
    }

    // Step 2: Merge scans into final map
    if(g_dynamic_removal_enable && dyn_ok){
      // Dynamic removal enabled: merge filtered_scans_*.pcd -> test.pcd
      LOG(INFO) << YELLOW << " ---> Merging filtered scans into " << g_map_name << " ... " << RESET;
      ProcessCaceMap(g_map_name, true);

      // Save original unfiltered scans as test_ori.pcd backup directly
      size_t dot_pos = g_map_name.find_last_of('.');
      std::string ori_name = (dot_pos != std::string::npos)
          ? g_map_name.substr(0, dot_pos) + "_ori" + g_map_name.substr(dot_pos)
          : g_map_name + "_ori";
      LOG(INFO) << YELLOW << " ---> Saving original unfiltered scans as " << ori_name << " ..." << RESET;
      ProcessCaceMap(ori_name, false);
    } else {
      // 动态剔除关闭或失败：直接合并原始 scans_*.pcd -> test.pcd
      LOG(INFO) << YELLOW << " ---> Merging original scans into " << g_map_name << " ... " << RESET;
      ProcessCaceMap(g_map_name, false);
    }

    LOG(INFO) << GREEN << " ---> Process cace map success. " << RESET;
    
    // Close SC-PGO output file
    if(g_sc_pgo_enable && sc_pgo_odom_file_.is_open()){
      sc_pgo_odom_file_.close();
      LOG(INFO) << GREEN << " ---> [SC-PGO] Output complete: " 
                << sc_pgo_index_ << " keyframes saved" << RESET;
    }
    return;
  }

  LOG(INFO) << YELLOW << " ---> Saving map..... " << RESET;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if(!point_map_->empty()){
      std::string save_map_dir = g_save_map_dir;
      if (!save_map_dir.empty() && save_map_dir[0] != '/') {
        save_map_dir = g_root_dir + save_map_dir;
      }
      std::string map_name = save_map_dir + "/" + g_map_name;
      LOG(INFO) << YELLOW << " ---> Save map to: " << map_name << RESET;
      pcl::VoxelGrid<PointType> voxel_fliter;
      PointCloudType latst_map;
      voxel_fliter.setInputCloud(point_map_);
      voxel_fliter.setLeafSize(g_map_ds_size, g_map_ds_size, g_map_ds_size);
      voxel_fliter.filter(latst_map);
      if(latst_map.size() > 0){
        latst_map.width = latst_map.size();
        latst_map.height = 1;
        latst_map.is_dense = false;
      }
      pcl::io::savePCDFileBinary(map_name, latst_map);
      LOG(INFO) << GREEN << " ---> Save map success. File: " << map_name << RESET;
      LOG(INFO) << GREEN << " ---> Map size: " << latst_map.size() << RESET;
    }
  }
  
  // Close SC-PGO output file
  if(g_sc_pgo_enable && sc_pgo_odom_file_.is_open()){
    sc_pgo_odom_file_.close();
    LOG(INFO) << GREEN << " ---> [SC-PGO] Output complete: " 
              << sc_pgo_index_ << " keyframes saved" << RESET;
  }
}


inline double get_cpu_time_seconds() {
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 +
         usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
}

/// IMU 前向传播 + 点云去畸变：在 IMU 采样点间线性插值旋转/平移，
/// 将每个点校正到扫描结束时刻的位姿，使用小角度近似避免 SLERP 开销
void SuperLIO::Propagation_Undistort(){
  propagate_states_.clear();
  propagate_states_.emplace_back(kf_->GetDynamicState());
  kf_->SetObsTime(measures_.lidar.end_time);
  for (auto &imu : measures_.imu) {
    // 断档冻结：dt 超过上限只对齐时间基准、不积分，避免把断档期的冲击加速度外推成真实运动
    kf_->Predict(imu, g_max_imu_dt);
    propagate_states_.emplace_back(kf_->GetDynamicState());
  }

  const SE3 T_end = kf_->GetSE3();
  T_predicted_end_ = T_end;  // save for delta correction after ESKF update
  // 构建每个区间的陀螺仪序列（去畸变 omega_body 用，异步 dense 也复用）；
  // 必须减零偏，否则把随时间慢漂的 bg 当机体角速度，畸变量级 ~1°
  std::vector<V3> imu_gyr;
  imu_gyr.reserve(measures_.imu.size());
  {
    const V3 bg = kf_->GetSysState().bg;
    for (auto &imu : measures_.imu) {
      imu_gyr.emplace_back(imu.gyr - bg);
    }
  }

  undistortCloud(measures_.lidar.pc, propagate_states_, imu_gyr,
                 measures_.lidar.start_time, T_end, scan_undistort_full_);
}

/// 通用去畸变：对 raw_pc 按 IMU 传播轨迹(propagate_states)去畸变到 out_pc。
/// 实时抽稀点与异步全量点共用此函数；imu_gyr 为每个区间原始陀螺仪(长度=区间数)。
void SuperLIO::undistortCloud(const pcl::PointCloud<PointXTZIT>::Ptr& raw_pc,
                              const std::vector<DynamicState>& propagate_states,
                              const std::vector<V3>& imu_gyr,
                              double start_time,
                              const SE3& T_end,
                              CloudPtr& out_pc){
  const M3  R_inv = T_end.R_.transpose();
  const V3  T_end_t = T_end.t_;

  std::size_t ptsize = raw_pc->points.size();
  out_pc->resize(ptsize);

  const size_t M = propagate_states.size();
  if (M < 2) {
    // 没有 IMU 区间时不能做运动补偿，但仍须复制完整字段并剔除非法点。
    size_t write_idx = 0;
    for (size_t i = 0; i < ptsize; ++i) {
      const auto& pt = raw_pc->points[i];
      if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
      if (pt.x * pt.x + pt.y * pt.y + pt.z * pt.z >= g_maxrange2) continue;
      auto& dst = out_pc->points[write_idx++];
      dst.x = pt.x;
      dst.y = pt.y;
      dst.z = pt.z;
      dst.intensity = pt.intensity;
    }
    out_pc->resize(write_idx);
    return;
  }

  // Pre-compute per-interval constants to avoid redundant work.
  struct IntervalCache {
    M3 R_end_inv_R_h;    // R_inv * R_h
    V3 t_base;           // R_inv * (p_h - T_end_t)
    V3 v_base;           // R_inv * v_h
    V3 acc_base;         // R_inv * acc_t * 0.5
    V3 omega_body;       // body-frame angular velocity for small-angle Exp
    double dt_inv;       // 1.0 / dt
    double time_start;   // interval start time
    double time_end;     // interval end time
    bool valid;          // 时间连续且 dt 合理，允许用于点运动补偿
  };

  std::vector<IntervalCache> interval_cache(M - 1);
  for (size_t j = 0; j + 1 < M; ++j) {
    const auto& s0 = propagate_states[j];
    const auto& s1 = propagate_states[j + 1];
    auto& ic = interval_cache[j];
    ic.R_end_inv_R_h = R_inv * s0.R;
    ic.t_base = R_inv * (s0.p - T_end_t);
    ic.v_base = R_inv * s0.v;
    ic.acc_base = 0.5 * R_inv * s1.a;
    // Use raw gyro from the IMU that drove this interval, not state-derived w.
    // State-derived w lags by one Predict call and causes skew during
    // direction reversals (state.w still reflects old rotation direction).
    ic.omega_body = (j < imu_gyr.size()) ? imu_gyr[j] : s0.w;
    ic.time_start = s0.time;
    ic.time_end = s1.time;
    const double dt = s1.time - s0.time;
    // 正常 IMU 间隔约 5 ms。0.25 s 已覆盖调度抖动；更大的区间不能用于
    // tau 多项式外推，尤其要拦住 reset 时间从 0 跳到 ROS 纪元的首个区间。
    ic.valid = std::isfinite(dt) && dt > 0.0 && dt <= 0.25;
    ic.dt_inv = ic.valid ? 1.0 / dt : 0.0;
  }

  // 预提取 offset_time 到连续数组，改善 cache 局部性
  const double front_time = propagate_states.front().time;
  const double back_time = propagate_states.back().time;
  if (!std::isfinite(front_time) || !std::isfinite(back_time) || back_time <= front_time) {
    LOG(WARNING) << "[Undistort] IMU 传播时间区间无效: front=" << front_time
                 << " back=" << back_time << "，本帧不做去畸变";
    out_pc->clear();
    return;
  }
  // 点时间只允许落在本次扫描对应的 IMU 覆盖区间。正常 Livox 帧内 offset
  // 约 0~0.1 s；若时间戳/reset 基准相差整个 ROS 纪元，绝不能外推。
  const double max_point_time_skew = std::max(1.0, back_time - front_time + 0.25);
  size_t rejected_time = 0;
  size_t rejected_range = 0;
  size_t rejected_result = 0;
  auto log_rejections = [&]() {
    if (rejected_time + rejected_range + rejected_result == 0) return;
    static long log_count = 0;
    if (++log_count % 20 == 1) {
      LOG(WARNING) << "[Undistort] 剔除无有效 IMU 覆盖/超量程/非法结果点: time="
                   << rejected_time << " range=" << rejected_range
                   << " result=" << rejected_result << "（第 " << log_count << " 次）";
    }
  };
  std::vector<double> offset_times(ptsize);
  for (size_t i = 0; i < ptsize; ++i) {
    offset_times[i] = start_time + raw_pc->points[i].offset_time;
  }

  size_t j = 0;             // cached interval index
  size_t write_idx = 0;     // 压缩写入位置：尾部不可去畸变的点被剔除

  for (size_t idx = 0; idx < ptsize; ++idx) {
    const auto& pt = raw_pc->points[idx];

    const float raw_norm2 = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z) ||
        raw_norm2 <= g_blind2 || raw_norm2 >= g_maxrange2) {
      ++rejected_range;
      continue;
    }

    const double query_time = offset_times[idx];
    if (!std::isfinite(query_time) || query_time < front_time ||
        query_time > back_time ||
        std::fabs(query_time - start_time) > max_point_time_skew) {
      // 同时拒绝早于首个 IMU 状态的点。tau<0 的二次项同样会把坐标放大；
      // 1214 的 1e17 m 异常点即对应 reset 后时间基准不一致的边界。
      ++rejected_time;
      continue;
    }

    auto& pt_full = out_pc->points[write_idx++];
    pt_full.intensity = pt.intensity;

    // Advance j while next interval starts before query_time
    while (j + 1 < M - 1 && interval_cache[j + 1].time_start <= query_time) ++j;

    const auto& ic = interval_cache[j];
    const double tau = query_time - ic.time_start;
    if (!ic.valid || !std::isfinite(tau) || tau < -1e-6 ||
        (ic.time_end > ic.time_start && tau > ic.time_end - ic.time_start + 1e-6)) {
      --write_idx;  // 回收本点槽位，后续有效点前移覆盖
      ++rejected_time;
      continue;
    }

    // 2nd-order Exp(omega*tau) approximation.
    const float px = pt.x, py = pt.y, pz = pt.z;
    const float ox = ic.omega_body[0], oy = ic.omega_body[1], oz = ic.omega_body[2];
    const float tau_f = tau;
    const float htau2 = 0.5f * tau_f * tau_f;
    const float cx = oy*pz - oz*py;
    const float cy = oz*px - ox*pz;
    const float cz = ox*py - oy*px;
    const float c2x = oy*cz - oz*cy;
    const float c2y = oz*cx - ox*cz;
    const float c2z = ox*cy - oy*cx;
    const float mx = px + cx*tau_f + c2x*htau2;
    const float my = py + cy*tau_f + c2y*htau2;
    const float mz = pz + cz*tau_f + c2z*htau2;
    const M3& R = ic.R_end_inv_R_h;
    const float rx = R(0,0)*mx + R(0,1)*my + R(0,2)*mz;
    const float ry = R(1,0)*mx + R(1,1)*my + R(1,2)*mz;
    const float rz = R(2,0)*mx + R(2,1)*my + R(2,2)*mz;
    const float tau2_f = tau_f * tau_f;
    pt_full.x = rx + ic.t_base[0] + ic.v_base[0]*tau_f + ic.acc_base[0]*tau2_f;
    pt_full.y = ry + ic.t_base[1] + ic.v_base[1]*tau_f + ic.acc_base[1]*tau2_f;
    pt_full.z = rz + ic.t_base[2] + ic.v_base[2]*tau_f + ic.acc_base[2]*tau2_f;
    if (!std::isfinite(pt_full.x) || !std::isfinite(pt_full.y) || !std::isfinite(pt_full.z)) {
      // 上面已递增 write_idx；用后续有效点覆盖该槽位即可。
      --write_idx;
      ++rejected_result;
    }
  }
  out_pc->resize(write_idx);
  log_rejections();
}


/// 位姿信任域：Observe() 之后的裁决。
/// 判据是「相对最近可信位姿的单帧跳变」——正常帧只有帧间运动（10Hz、2m/s 约 0.2m），
/// 一旦跳变超阈值，说明本次配准要么被断档后的坏先验带偏，要么撞上了错误极小值。
/// 处置分两种：
///  - 正常态跳变超阈值：撤销本次激光修正（回滚到 IMU 先验），进入 LOST；
///  - LOST：继续影子配准，每帧把位姿往配准结果限速拉一小步（slew），
///    直到修正量连续 N 帧都很小才重新接受观测。
/// LOST 期间只暂停 IVox 建图，odom/TF/点云仍按当前位姿全量输出（空中以飞行为先）。
void SuperLIO::checkPoseTrust(const SysState& sys_pred, const ESKF::COV& cov_pred){
  if(!g_trust_guard_en){ return; }

  constexpr double kRad2Deg = 57.29577951308232;
  const BASIC::SE3 T_post = kf_->GetSE3();
  const BASIC::SE3& T_pred = T_predicted_end_;   // 本帧 IMU 先验

  const double corr_p = (T_post.t_ - T_pred.t_).norm();
  const double corr_r = BASIC::SO3(T_post.R_.transpose() * T_pred.R_).log_vee().norm() * kRad2Deg;

  if(!lost_){
    if(!stable_pose_valid_){
      stable_pose_ = T_post;
      stable_pose_valid_ = true;
      return;
    }
    const double jump_p = (T_post.t_ - stable_pose_.t_).norm();
    const double jump_r = BASIC::SO3(T_post.R_.transpose() * stable_pose_.R_).log_vee().norm() * kRad2Deg;

    if(jump_p > g_trust_jump_max || jump_r > g_trust_jump_rot_max){
      kf_->RollbackToState(sys_pred, cov_pred);
      lost_ = true;
      lost_recover_streak_ = 0;
      ++trust_reject_total_;
      last_trust_log_wall_ = std::chrono::steady_clock::now();
      LOG(WARNING) << "[Trust] 单帧跳变 " << jump_p << " m / " << jump_r
                   << " deg 超阈值(" << g_trust_jump_max << " m / "
                   << g_trust_jump_rot_max << " deg)，撤销本次激光修正、进入 LOST："
                   << "暂停建图，位姿/TF/点云继续全量输出（累计否决 "
                   << trust_reject_total_ << " 次）";
      return;
    }
    stable_pose_ = T_post;   // 正常帧：刷新可信位姿锁存
    return;
  }

  // ===== LOST：影子配准 + 限速再锚定 =====
  // 断档（如雷达掉线 2s 后接回）后，IMU 先验与真实位姿可能差出米级：
  //   - 一次性接受配准结果 → 位姿瞬间跳变，下游（PX4/ego planner）直接甩飞；
  //   - 完全否决配准结果 → 位姿永久停在断档前的位置，永远回不到真实位姿。
  // 折中策略：把「先验 → 配准结果」的修正量按每帧最大平移/旋转切成小步，
  // 逐帧把状态拉回配准结果（配准结果与冻结前的局部地图是一致的，因此是可信锚点）。
  const bool converged = (corr_p <= g_trust_corr_max && corr_r <= g_trust_corr_rot_max);
  lost_recover_streak_ = converged ? (lost_recover_streak_ + 1) : 0;

  if(converged && lost_recover_streak_ >= g_lost_recover_frames){
    lost_ = false;
    lost_recover_streak_ = 0;
    stable_pose_ = T_post;
    stable_pose_valid_ = true;
    LOG(WARNING) << "[Trust] 连续 " << g_lost_recover_frames
                 << " 帧修正量收敛(" << corr_p << " m / " << corr_r
                 << " deg)，退出 LOST，恢复建图";
    return;
  }

  // 限速接近：p / R 各走一步，剩余残差留到下一帧继续收敛
  SysState sys_fix = sys_pred;
  {
    V3 dp = T_post.t_ - sys_pred.p;
    const double dp_n = dp.norm();
    if(dp_n > g_lost_slew_p && dp_n > 1e-9){
      dp *= (g_lost_slew_p / dp_n);
    }
    sys_fix.p = sys_pred.p + dp;

    V3 dr = BASIC::SO3(sys_pred.R.R().transpose() * T_post.R_).log_vee();
    const double dr_d = dr.norm() * kRad2Deg;
    if(dr_d > g_lost_slew_r && dr_d > 1e-9){
      dr *= (g_lost_slew_r / dr_d);
    }
    sys_fix.R = sys_pred.R * BASIC::SO3::Exp(dr);
  }
  kf_->RollbackToState(sys_fix, cov_pred);
  ++trust_reject_total_;

  const auto now = std::chrono::steady_clock::now();
  if(std::chrono::duration<double>(now - last_trust_log_wall_).count() > 5.0){
    last_trust_log_wall_ = now;
    LOG(WARNING) << "[Trust] LOST 保持: corr=" << corr_p << " m / " << corr_r
                 << " deg, streak=" << lost_recover_streak_ << "/"
                 << g_lost_recover_frames << "，本帧限速修正 "
                 << g_lost_slew_p << " m / " << g_lost_slew_r
                 << " deg，建图暂停，位姿输出不中断";
  }
}

/// Apply ESKF correction delta to deskewed clouds.
/// After Observe() corrects the pose, the deskewed cloud (which used
/// IMU-predicted trajectory) is slightly misaligned with the corrected body frame.
/// ΔT = T_corrected^{-1} * T_predicted  transforms deskewed points into the
/// corrected body frame, making them self-consistent with the corrected pose.
/// Also updates points_body_v3_ so UpdateMap() uses the corrected points.
void SuperLIO::ApplyDeltaCorrection() {
  const SE3 T_corrected = kf_->GetSE3();
  const SE3 T_pred = T_predicted_end_;

  // ΔR = R_corrected^T * R_predicted
  // Δp = R_corrected^T * (p_predicted - p_corrected)
  const M3  dR = T_corrected.R_.transpose() * T_pred.R_;
  const V3  dp = T_corrected.R_.transpose() * (T_pred.t_ - T_corrected.t_);

  // Apply to full-resolution cloud
  if (scan_undistort_full_ && !scan_undistort_full_->empty()) {
    for (auto& pt : scan_undistort_full_->points) {
      const float px = pt.x, py = pt.y, pz = pt.z;
      pt.x = dR(0,0)*px + dR(0,1)*py + dR(0,2)*pz + dp[0];
      pt.y = dR(1,0)*px + dR(1,1)*py + dR(1,2)*pz + dp[1];
      pt.z = dR(2,0)*px + dR(2,1)*py + dR(2,2)*pz + dp[2];
    }
    removeInvalidPoints(*scan_undistort_full_, true);
  }

  // Apply to downsampled cloud (subset of full cloud, corrected independently)
  if (ds_undistort_ && !ds_undistort_->empty()) {
    for (auto& pt : ds_undistort_->points) {
      const float px = pt.x, py = pt.y, pz = pt.z;
      pt.x = dR(0,0)*px + dR(0,1)*py + dR(0,2)*pz + dp[0];
      pt.y = dR(1,0)*px + dR(1,1)*py + dR(1,2)*pz + dp[1];
      pt.z = dR(2,0)*px + dR(2,1)*py + dR(2,2)*pz + dp[2];
    }
    removeInvalidPoints(*ds_undistort_, true);
  }

  // Re-sync points_body_v3_ for UpdateMap() consistency
  const size_t ptsize = ds_undistort_->size();
  points_body_v3_.resize(ptsize);
  for (size_t i = 0; i < ptsize; ++i) {
    const auto& pt = ds_undistort_->points[i];
    points_body_v3_[i] = V3(pt.x, pt.y, pt.z);
  }
}

/// Body cloud is now published from Output() with state.timestamp (post-ESKF),
/// ensuring timestamp sync with lio/odom for downstream PGO consumption.
/// PublishBodyCloud is kept as no-op to preserve call sites; low-latency
/// visualization now uses the post-ESKF cloud (latency cost: ~5-20ms).
void SuperLIO::PublishBodyCloud() {
  // Body cloud publishing moved to Output() for timestamp consistency with odom.
  return;
}

void SuperLIO::DownSample(){
  voxel_grid_fliter_.setInputCloud(scan_undistort_full_);
  voxel_grid_fliter_.filter(ds_undistort_);

  // 越界防护：Observe() 用点序号直接索引 effect_mask_[20000] / effect_knn_mask_[20000]，
  // 并且以同一序号访问 abcd_vec_ / effect_knn_idxs_（均按 20000 预分配）。
  // 点数一旦超限就是堆越界写，行为不可预测（静默错乱或卡死），因此在降采样出口
  // 统一封顶，让 Observe / UpdateMap 看到一致的点数。
  constexpr std::size_t kMaxObservePoints = 20000;
  if(ds_undistort_->size() > kMaxObservePoints){
    static long warn_cnt = 0;
    if(++warn_cnt % 50 == 1){
      LOG(WARNING) << "[DownSample] 单帧点数 " << ds_undistort_->size()
                   << " 超过配准上限 " << kMaxObservePoints << "，已截断（累计 "
                   << warn_cnt << " 帧）";
    }
    ds_undistort_->resize(kMaxObservePoints);
    ds_undistort_->width = static_cast<uint32_t>(kMaxObservePoints);
    ds_undistort_->height = 1;
  }
}


void SuperLIO::DownSampleOnly(){
  // Directly process raw point cloud without IMU propagation.
  // NOTE: filter_rate/intensity_filter are already applied by ROSWrapper
  // at the point cloud input stage, so measures_.lidar.pc is pre-filtered.
  // Here we only apply range filter and voxel grid filter.
  
  scan_undistort_full_->clear();
  ds_undistort_->clear();
  
  auto& raw_pc = measures_.lidar.pc;
  std::size_t ptsize = raw_pc->size();

  for (size_t i = 0; i < ptsize; ++i) {
    const auto& pt = raw_pc->points[i];
    double dis = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
    if (dis > g_blind2 && dis < g_maxrange2) {
      pcl::PointXYZI pt_out;
      pt_out.x = pt.x;
      pt_out.y = pt.y;
      pt_out.z = pt.z;
      pt_out.intensity = pt.intensity;
      scan_undistort_full_->push_back(pt_out);
    }
  }
  
  // Apply voxel grid filter if enabled
  if(g_enable_downsample && !scan_undistort_full_->empty()){
    voxel_grid_fliter_.setInputCloud(scan_undistort_full_);
    voxel_grid_fliter_.filter(ds_undistort_);
  }else{
    *ds_undistort_ = *scan_undistort_full_;
  }
}

/// ESKF 观测更新：对每个点查询 IVox 邻域、拟合平面、构建雅可比，
/// 迭代更新状态；首次迭代直接顺序访问，后续迭代使用紧凑索引
void SuperLIO::Observe(){
  kf_->setGravityParams(g_gravity_obs_en, g_acc_max, g_acc_lpf_tau, g_gravity_sigma);
  size_t ptsize = ds_undistort_->size();

  // P0-1：effect_mask_ / abcd_vec_ 等为定长数组（20000），超限会越界；宁少不越界。
  // DownSample() 已在出口封顶，这里是防止 enable_downsample 关闭等路径绕过该保护。
  if (ptsize > 20000) {
    LOG(WARNING) << "[Observe] ptsize " << ptsize << " exceeds 20000"
                 << ", truncated (tune lio.sensor.filter_rate / enable_downsample)";
    ptsize = 20000;
  }
  
  static std::vector<float> _lengths;
  // 法向质量权重：首轮按平面拟合残差算一次，后续迭代沿用（默认 1.0 = 不带权）
  static std::vector<float> _w_quality;
  points_body_v3_.resize(ptsize);
  _lengths.resize(ptsize);
  _w_quality.assign(ptsize, 1.0f);

  effect_knn_num_ = ptsize;
  // Don't iota effect_knn_idxs_ yet — first iteration uses direct indexing

  for (size_t i = 0; i < ptsize; ++i) {
    const auto& point_body_pcl = ds_undistort_->points[i];
    points_body_v3_[i] = V3(point_body_pcl.x, point_body_pcl.y, point_body_pcl.z);
    _lengths[i] = points_body_v3_[i].norm();
  }

  ivox_->reset_max_group();
  int iter_num = 0;

  // 诊断（PR3）：更新前的预测状态与协方差，仅记录
  const SE3 diag_pose_pre = kf_->GetSE3();
  const V6  diag_cov_pv_pre = kf_->GetCovDiagPV();
  const V3  diag_cov_rot_pre = kf_->GetCovDiagRot();

  kf_->UpdateObserve([&, this](const ESKF::KFState &kf_state, M6 &HTVH, V6 &HTVr) {
    const SE3 pose = kf_state.pose;
    const bool need_converge = kf_state.need_converge;
    const M3d R_transpose = (pose.R_.transpose()).cast<double>();

    M6d sum_HTVH = M6d::Zero();
    V6d sum_HTVr = V6d::Zero();
    double sum_obs_w = 0.0;   // 仅诊断：Huber 后权重和
    int    n_eff_diag = 0;    // 仅诊断：有效平面点数
    KNNHeapType top_K;

    if (iter_num == 0) {
      // First iteration: direct sequential access, no indirect indexing
      for (size_t idx = 0; idx < ptsize; ++idx) {
        V3& point_body = points_body_v3_[idx];
        V3 point_world = pose * point_body;

        top_K.reset();
        ivox_->getTopK(point_world, top_K);
        if(top_K.count < 4){
          effect_mask_[idx] = false;
          effect_knn_mask_[idx] = false;
          continue;
        }
        effect_knn_mask_[idx] = true;
        double fit_res = 0.0;
        effect_mask_[idx] = calc_plane_coeff(top_K.count, top_K.points_, abcd_vec_[idx], &fit_res);
        if(!effect_mask_[idx]) continue;
        if(g_normal_weight_en){
          const float q = static_cast<float>(fit_res) /
                          static_cast<float>(std::max(1e-3, g_normal_sigma));
          _w_quality[idx] = 1.0f / (1.0f + q * q);
        }

        auto& abcd = abcd_vec_[idx];
        scalar error;
        effect_mask_[idx] = compute_error(abcd, point_world, _lengths[idx], error);
        if(!effect_mask_[idx]) continue;

        V3d normvec(abcd[0], abcd[1], abcd[2]);
        V3d nb = R_transpose * normvec;
        V3d point_body_d = point_body.cast<double>();
        V6d J;
        J.head<3>() = point_body_d.cross(nb);
        J.tail<3>() = normvec;

        // 距离自适应 Huber 核：残差超过阈值时线性降权，防止静止震荡
        const float huber_delta = g_huber_delta_base + g_huber_delta_scale * _lengths[idx];
        const float abs_error = std::abs(error);
        const float w_base = (abs_error <= huber_delta) ? g_obs_weight
                                                       : g_obs_weight * huber_delta / abs_error;
        const float w = g_normal_weight_en ? w_base * _w_quality[idx] : w_base;
        sum_HTVH += J * w * J.transpose();
        sum_HTVr -= J * w * error;
        sum_obs_w += static_cast<double>(w);
        ++n_eff_diag;
      }

      // Build compact index array for subsequent iterations
      int _effect_knn_num = 0;
      for (size_t i = 0; i < ptsize; ++i) {
        if(!effect_knn_mask_[i]) continue;
        effect_knn_idxs_[_effect_knn_num] = i;
        _effect_knn_num++;
      }
      effect_knn_num_ = _effect_knn_num;
    } else {
      // Subsequent iterations: use compacted indirect index
      for (size_t r_s = 0; r_s < effect_knn_num_; ++r_s) {
        int idx = effect_knn_idxs_[r_s];
        V3& point_body = points_body_v3_[idx];
        V3 point_world = pose * point_body;

        if(!need_converge){
          top_K.reset();
          ivox_->getTopK(point_world, top_K);
          if(top_K.count < 4){
            effect_mask_[idx] = false;
            effect_knn_mask_[idx] = false;
            continue;
          }
          effect_knn_mask_[idx] = true;
          effect_mask_[idx] = calc_plane_coeff(top_K.count, top_K.points_, abcd_vec_[idx]);
        }

        if(!effect_mask_[idx]) continue;

        auto& abcd = abcd_vec_[idx];
        scalar error;
        effect_mask_[idx] = compute_error(abcd, point_world, _lengths[idx], error);
        if(!effect_mask_[idx]) continue;

        V3d normvec(abcd[0], abcd[1], abcd[2]);
        V3d nb = R_transpose * normvec;
        V3d point_body_d = point_body.cast<double>();
        V6d J;
        J.head<3>() = point_body_d.cross(nb);
        J.tail<3>() = normvec;

        // 距离自适应 Huber 核：残差超过阈值时线性降权，防止静止震荡
        const float huber_delta = g_huber_delta_base + g_huber_delta_scale * _lengths[idx];
        const float abs_error = std::abs(error);
        const float w_base = (abs_error <= huber_delta) ? g_obs_weight
                                                       : g_obs_weight * huber_delta / abs_error;
        const float w = g_normal_weight_en ? w_base * _w_quality[idx] : w_base;
        sum_HTVH += J * w * J.transpose();
        sum_HTVr -= J * w * error;
        sum_obs_w += static_cast<double>(w);
        ++n_eff_diag;
      }

      if(!need_converge) {
        int _effect_knn_num = 0;
        for(size_t i = 0; i < effect_knn_num_; ++i){
          int idx = effect_knn_idxs_[i];
          if(!effect_knn_mask_[idx]) continue;
          effect_knn_idxs_[_effect_knn_num] = idx;
          _effect_knn_num++;
        }
        effect_knn_num_ = _effect_knn_num;
      }
    }

    HTVH = sum_HTVH.cast<scalar>();
    HTVr = sum_HTVr.cast<scalar>();

    // 诊断：保存本轮纯平面 H 与统计量（不参与估计）
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) obs_h_[r * 6 + c] = sum_HTVH(r, c);
    obs_sum_w_ = sum_obs_w;
    obs_n_eff_ = n_eff_diag;

    // 把激光信息量（归一化最小特征值 + 有效点数）交给 ESKF。
    // 重力观测强度与 odom 协方差失效膨胀都依赖它，因此无条件更新
    // （每帧一次 6x6 特征分解，开销可忽略）。
    {
      const double Lg = (g_debug_feature_length > 1e-6) ? g_debug_feature_length : 1.0;
      V6d scg;
      scg << Lg, Lg, Lg, 1.0, 1.0, 1.0;
      const M6d Hng = scg.asDiagonal() * sum_HTVH.cast<double>() * scg.asDiagonal();
      Eigen::SelfAdjointEigenSolver<M6d> egg(Hng);
      kf_->setLidarInfo(egg.info() == Eigen::Success ? egg.eigenvalues()(0) : 0.0,
                        static_cast<double>(n_eff_diag));
    }

    // 信息量门：H 近奇异时放弃本帧激光更新。只本帧不融合，不冻结位姿、
    // 不切换观测源；IMU 正常传播，下一帧 lam1 恢复即立即正常融合。
    if (g_info_gate_en) {
      const double Lf = (g_debug_feature_length > 1e-6) ? g_debug_feature_length : 1.0;
      V6d sc;
      sc << Lf, Lf, Lf, 1.0, 1.0, 1.0;
      const M6d Hn = sc.asDiagonal() * sum_HTVH.cast<double>() * sc.asDiagonal();
      Eigen::SelfAdjointEigenSolver<M6d> eg(Hn);
      if (eg.info() == Eigen::Success) {
        const double l1 = eg.eigenvalues()(0);
        const double l6 = eg.eigenvalues()(5);
        const bool low_info = (l1 < g_lam_min) ||
            (g_cond_max > 0.0 && l6 > g_cond_max * std::max(l1, 1e-12));
        if (low_info) {
          HTVH.setZero();
          HTVr.setZero();
          if (++info_gate_reject_cnt_ % 20 == 1)
            LOG(WARNING) << "[InfoGate] 信息量不足 lam1=" << l1 << " lam6=" << l6
                         << " n_eff=" << n_eff_diag << " -> 跳过本帧激光更新";
        }
      }
    }

    iter_num++;
  });

  // ===== 诊断：归一化信息矩阵全谱（lio.debug.level>=2），仅记录不参与估计 =====
  // 布局 [rot(0-2), pos(3-5)]；S=diag(L,L,L,1,1,1) 把旋转列换算到米制，
  // 使六个特征值与阈值具备统一物理量纲。H 为纯平面粗通道（不含截断）。
  if (g_debug_level >= 2 && obs_n_eff_ > 0) {
    if (!obs_csv_.is_open()) {
      const std::string dir = g_save_map_dir.empty() ? std::string(".") : g_save_map_dir;
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      obs_csv_.open(dir + "/observability.csv", std::ios::out | std::ios::trunc);
      obs_csv_ << std::setprecision(12);
      obs_csv_ << "t,feature_len,n_effect,sum_w,h_trace,h_mean_trace,"
                  "lam1,lam2,lam3,lam4,lam5,lam6";
      for (int c = 0; c < 6; ++c)
        for (int r = 0; r < 6; ++r) obs_csv_ << ",v" << (c + 1) << "_" << r;
      obs_csv_ << '\n';
    }
    M6d Hm;
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) Hm(r, c) = obs_h_[r * 6 + c];
    const double Lf = (g_debug_feature_length > 1e-6) ? g_debug_feature_length : 1.0;
    V6d sc;
    sc << Lf, Lf, Lf, 1.0, 1.0, 1.0;
    const M6d Hn = sc.asDiagonal() * Hm * sc.asDiagonal();
    Eigen::SelfAdjointEigenSolver<M6d> eso(Hn);
    const bool ok = (eso.info() == Eigen::Success);
    obs_csv_ << kf_->GetNavState().timestamp << ',' << Lf << ',' << obs_n_eff_ << ','
             << obs_sum_w_ << ',' << Hm.trace() << ','
             << (obs_sum_w_ > 1e-9 ? Hm.trace() / obs_sum_w_ : 0.0);
    for (int i = 0; i < 6; ++i) obs_csv_ << ',' << (ok ? eso.eigenvalues()(i) : 0.0);
    for (int c = 0; c < 6; ++c)
      for (int r = 0; r < 6; ++r) obs_csv_ << ',' << (ok ? eso.eigenvectors()(r, c) : 0.0);
    obs_csv_ << '\n';
    obs_csv_.flush();
  }

  // ===== 诊断：预测/后验一致性 innovation.csv（level>=2），仅记录 =====
  // 位姿创新 = 后验 - 预测（旋转取相对旋转 log，避免欧氏相减在 ±pi 处伪影）；
  // nim = r^T S^-1 r 以预测协方差为分母（帧级归一化创新指标，非严格卡方检验）。
  if (g_debug_level >= 2) {
    if (!innov_csv_.is_open()) {
      const std::string dir = g_save_map_dir.empty() ? std::string(".") : g_save_map_dir;
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      innov_csv_.open(dir + "/innovation.csv", std::ios::out | std::ios::trunc);
      innov_csv_ << std::setprecision(12);
      innov_csv_ << "t,dpos,drot_deg,nim,"
                    "pre_cov_p,pre_cov_r,post_cov_p,post_cov_r,post_cov_v,"
                    "bg_x,bg_y,bg_z,ba_x,ba_y,ba_z,vx,vy,vz\n";
    }
    const SE3 pose_post = kf_->GetSE3();
    const V3d d_p = (pose_post.t_ - diag_pose_pre.t_).cast<double>();
    const M3d dRm = (diag_pose_pre.R_.transpose() * pose_post.R_).cast<double>();
    const Eigen::AngleAxisd aa(dRm);
    const V3d d_r = aa.axis() * aa.angle();
    const double dpos = d_p.norm();
    const double drot_deg = aa.angle() * 180.0 / 3.14159265358979323846;
    double nim = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double vp = static_cast<double>(diag_cov_pv_pre(k));
      const double vr = static_cast<double>(diag_cov_rot_pre(k));
      if (vp > 1e-12) nim += d_p(k) * d_p(k) / vp;
      if (vr > 1e-12) nim += d_r(k) * d_r(k) / vr;
    }
    const V6 post_pv = kf_->GetCovDiagPV();
    const V3 post_rot = kf_->GetCovDiagRot();
    const auto ss = kf_->GetSysState();
    const auto ns = kf_->GetNavState();
    innov_csv_ << ns.timestamp << ',' << dpos << ',' << drot_deg << ',' << nim << ','
               << static_cast<double>(diag_cov_pv_pre.head<3>().sum()) << ','
               << static_cast<double>(diag_cov_rot_pre.sum()) << ','
               << static_cast<double>(post_pv.head<3>().sum()) << ','
               << static_cast<double>(post_rot.sum()) << ','
               << static_cast<double>(post_pv.tail<3>().sum()) << ','
               << ss.bg(0) << ',' << ss.bg(1) << ',' << ss.bg(2) << ','
               << ss.ba(0) << ',' << ss.ba(1) << ',' << ss.ba(2) << ','
               << ns.v(0) << ',' << ns.v(1) << ',' << ns.v(2) << '\n';
    innov_csv_.flush();
  }

  // ===== 影子模式：方向权重序列（只记录，不接入滤波）=====
  // w_i = lam_i/(lam_i+lambda_ref)，经下限限幅、帧间低通与速率限制后落盘。
  // 用于在真实数据上验证权重序列的数值稳定性；接入观测协方差是后续阶段。
  if (g_shadow_en && obs_n_eff_ > 0) {
    if (!shadow_csv_.is_open()) {
      const std::string dir = g_save_map_dir.empty() ? std::string(".") : g_save_map_dir;
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      shadow_csv_.open(dir + "/shadow_weights.csv", std::ios::out | std::ios::trunc);
      shadow_csv_ << std::setprecision(10);
      shadow_csv_ << "t,L,n_effect,lambda_ref,"
                     "lam1,lam2,lam3,lam4,lam5,lam6,"
                     "w1,w2,w3,w4,w5,w6,"
                     "ws1,ws2,ws3,ws4,ws5,ws6,"
                     "dw_max,clamp_cnt,v1_dot_prev\n";
    }
    M6d Hm;
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c) Hm(r, c) = obs_h_[r * 6 + c];
    const double Lf = (g_debug_feature_length > 1e-6) ? g_debug_feature_length : 1.0;
    V6d sc;
    sc << Lf, Lf, Lf, 1.0, 1.0, 1.0;
    const M6d Hn = sc.asDiagonal() * Hm * sc.asDiagonal();
    Eigen::SelfAdjointEigenSolver<M6d> eso(Hn);
    if (eso.info() == Eigen::Success) {
      const auto cl = [](double v, double lo, double hi) {
        return v < lo ? lo : (v > hi ? hi : v);
      };
      const double lam_ref = std::max(1e-9, g_shadow_lambda_ref);
      const double wmin = cl(g_shadow_w_min, 0.0, 1.0);
      const double alpha = cl(g_shadow_alpha, 0.0, 1.0);
      const double maxdw = std::max(1e-6, g_shadow_max_dw);
      V6d lam, w, ws;
      int clamp_cnt = 0;
      double dw_max = 0.0;
      for (int i = 0; i < 6; ++i) {
        lam(i) = eso.eigenvalues()(i);
        w(i) = lam(i) / (lam(i) + lam_ref);
        if (w(i) < wmin) {
          w(i) = wmin;
          ++clamp_cnt;
        }
        const double prev = shadow_has_prev_ ? shadow_w_prev_[i] : w(i);
        double cand = alpha * w(i) + (1.0 - alpha) * prev;
        const double d = cand - prev;
        if (std::abs(d) > maxdw) cand = prev + (d > 0 ? maxdw : -maxdw);
        ws(i) = cand;
        dw_max = std::max(dw_max, std::abs(cand - prev));
        shadow_w_prev_[i] = cand;
      }
      const V6d v1 = eso.eigenvectors().col(0);
      double dot = 0.0;
      for (int k = 0; k < 6; ++k) dot += v1(k) * shadow_v1_prev_[k];
      const double dot_prev = shadow_has_prev_ ? std::abs(dot) : 1.0;
      shadow_csv_ << kf_->GetNavState().timestamp << ',' << Lf << ',' << obs_n_eff_ << ','
                   << lam_ref;
      for (int i = 0; i < 6; ++i) shadow_csv_ << ',' << lam(i);
      for (int i = 0; i < 6; ++i) shadow_csv_ << ',' << w(i);
      for (int i = 0; i < 6; ++i) shadow_csv_ << ',' << ws(i);
      shadow_csv_ << ',' << dw_max << ',' << clamp_cnt << ',' << dot_prev << '\n';
      shadow_csv_.flush();
      for (int k = 0; k < 6; ++k) shadow_v1_prev_[k] = v1(k);
      shadow_has_prev_ = true;
    }
  }

  frame_num_++;
}


/// 更新 IVox 地图：将去畸变后的点云添加到地图中
/// 分段计时：g_time_eva 时分别统计世界系变换 [MapTransform] 与地图插入 [MapInsert]。
/// 实测 [UpdateMap] 峰值 ~17.8 ms，是整条链路最大的单帧尖峰，需要定位是变换还是插入。
void SuperLIO::UpdateMap() {
  const size_t ptsize = ds_undistort_->size();
  if (ptsize == 0) return;
  
  last_pose_ = kf_->GetSE3();
  points_world_v3_.resize(ptsize);
  
  const auto R = last_pose_.R_;
  const auto t = last_pose_.t_;

  auto transform_body_to_world = [&]() {
    for (size_t i = 0; i < ptsize; ++i) {
      const auto& pt = points_body_v3_[i];
      points_world_v3_[i] = R * pt + t;
    }
  };
  auto insert_into_map = [this]() { ivox_->insert(points_world_v3_); };

  if (g_time_eva) {
    time_record_.Evaluate(transform_body_to_world, "[MapTransform]");
    time_record_.Evaluate(insert_into_map,       "[MapInsert]");
  } else {
    transform_body_to_world();
    insert_into_map();
  }
}


/// 输出当前帧结果：body 系点云 + 世界系点云 + odom（统一使用 state.timestamp）
void SuperLIO::Output(){
  auto state = kf_->GetNavState();

  OutputData output_data;
  output_data.state = state;
  output_data.body_omega = kf_->GetDynamicState().w;
  output_data.lidar_receive_time = measures_.lidar.receive_time;
  output_data.is_undistort_only = g_lio_only_undistort || g_downsample_only;
  output_data.lidar_frame = current_lidar_frame_;

  // body cloud: published with state.timestamp (same as odom) for PGO sync
  if (g_visual_map_body) {
    static int count_body = -1;
    count_body++;
    if (count_body % g_pub_step == 0) {
      count_body = 0;
      output_data.body_pc.reset(new PointCloudType());
      *output_data.body_pc = *scan_undistort_full_;
      output_data.has_body_pc = true;
    }
  }

  // downsample_only mode: output without transformation
  if(g_downsample_only){
    output_data.state.timestamp = measures_.lidar.start_time;
    if(g_visual_map){
      static int count = -1;
      count++;
      if(count % g_pub_step == 0){
        count = 0;
        output_data.world_pc.reset(new PointCloudType());
        *output_data.world_pc = *scan_undistort_full_;
        output_data.has_world_pc = true;
      }
    }
  }
  else if(g_lio_only_undistort){
    if(g_visual_map){
      static int count = -1;
      count++;
      if(count % g_pub_step == 0){
        count = 0;
        output_data.world_pc.reset(new PointCloudType());
        *output_data.world_pc = *scan_undistort_full_;
        output_data.has_world_pc = true;
      }
    }
  }else{
    const Eigen::Matrix3f Rf = state.R.R_.cast<float>();
    const Eigen::Vector3f tf = state.p.cast<float>();

    if(g_visual_map){
      static int count = -1;
      count++;
      if(count % g_pub_step == 0){
        count = 0;
        output_data.world_pc.reset(new PointCloudType());
        transformPointCloudRt(*scan_undistort_full_, *output_data.world_pc, Rf, tf);
        output_data.has_world_pc = true;
      }
    }
  }

  {
    std::lock_guard<std::mutex> lock(output_mutex_);
    if(output_queue_.size() > 5){
      output_queue_.pop();
    }
    output_queue_.push(std::move(output_data));
  }
  output_cv_.notify_one();
}

void SuperLIO::OutputThread(){
  while(output_running_){
    OutputData data;
    {
      std::unique_lock<std::mutex> lock(output_mutex_);
      output_cv_.wait(lock, [this]{
        return !output_queue_.empty() || !output_running_;
      });
      
      if(!output_running_ && output_queue_.empty()){
        break;
      }
      
      if(output_queue_.empty()){
        continue;
      }
      
      data = std::move(output_queue_.front());
      output_queue_.pop();
    }

    // odom is always published with state.timestamp (same as body/world cloud)
    if (!data.is_undistort_only) {
      data_wrapper_->pub_odom(data.state, data.body_omega);
    }

    if (data.has_body_pc && data.body_pc) {
      data_wrapper_->pub_cloud_body(data.body_pc, data.state.timestamp);
      if(data.lidar_receive_time > 0.0){
        auto now_s = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        double lat_ms = (now_s - data.lidar_receive_time) * 1000.0;
        data_wrapper_->recordLatency("[Lidar->BodyCloud]", lat_ms);
      }
    }

    if(data.has_world_pc && data.world_pc){
      if(data.is_undistort_only){
        data_wrapper_->pub_cloud_world_undistort_only(data.world_pc, data.state.timestamp, data.lidar_frame);
      }else{
        data_wrapper_->pub_cloud_world(data.world_pc, data.state.timestamp);
      }
      
      // Record end-to-end latency: lidar receive → cloud_world publish
      if(data.lidar_receive_time > 0.0){
        auto now_s = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        double lat_ms = (now_s - data.lidar_receive_time) * 1000.0;
        data_wrapper_->recordLatency("[Lidar->CloudWorld]", lat_ms);
      }
    }
  }
}

void SuperLIO::printTimeRecord(){
  if(!g_time_eva) return;
  time_record_.PrintAll();
  data_wrapper_->printLatencies();
}


/// 周期任务：由 1Hz 定时器驱动。看门狗每拍都检查；性能统计仍按 60s 窗口打印。
void SuperLIO::periodicTimeReport(){
  watchdogCheck();

  if(!g_time_eva) return;
  if(++report_tick_count_ < 60) return;
  report_tick_count_ = 0;

  time_record_.PrintAndClear();
  if (ivox_) {
    // M.29：把插入统计与表规模打到同一个计时窗口，便于判断残余峰值是否与扩容/淘汰同窗
    auto s = ivox_->takeStats();
    std::cout << " > [ MapStats ] size=" << ivox_->mapSize()
              << " buckets=" << ivox_->bucketCount()
              << " new_voxel=" << s.n_new
              << " evict=" << s.n_evict << std::endl;
  }
  data_wrapper_->printLatencies();
  data_wrapper_->clearLatencies();
}


/// 实时链路看门狗：心跳只在一帧完整走完（配准+建图+输出）后刷新，
/// 因此任何静默 return / 持锁卡死都会如实体现在 idle 时间上。
/// 本函数运行在独立回调组的定时器线程上，即使 process 线程卡在 ESKF 的持锁区里，
/// 也仍能照常执行 —— 这正是原实现缺失的可观测性。
void SuperLIO::watchdogCheck(){
  const auto now = std::chrono::steady_clock::now();
  if(!watchdog_armed_){
    watchdog_armed_ = true;
    last_ok_frame_wall_ = now;
    last_watchdog_log_wall_ = now;
    return;
  }

  const double idle_s = std::chrono::duration<double>(now - last_ok_frame_wall_).count();
  if(idle_s < 3.0){ return; }
  if(std::chrono::duration<double>(now - last_watchdog_log_wall_).count() < 10.0){ return; }
  last_watchdog_log_wall_ = now;

  // 逐段探测：try_lock 拿不到即说明有线程正卡在该段的持锁区里
  size_t dense_n = 0, save_n = 0;
  bool dense_locked = true, save_locked = true, dense_busy = false;
  {
    std::unique_lock<std::mutex> lk(dense_mutex_, std::try_to_lock);
    if(lk.owns_lock()){ dense_locked = false; dense_n = dense_queue_.size(); dense_busy = dense_busy_; }
  }
  {
    std::unique_lock<std::mutex> lk(save_mutex_, std::try_to_lock);
    if(lk.owns_lock()){ save_locked = false; save_n = save_queue_.size(); }
  }

  size_t lidar_n = 0, imu_n = 0;
  double last_imu = -1.0, last_lidar = -1.0;
  const bool got_buf = (data_wrapper_ != nullptr) &&
      data_wrapper_->getBufferStats(lidar_n, imu_n, last_imu, last_lidar);

  LOG(WARNING) << "[Watchdog] 已 " << idle_s << " s 未产出有效帧"
               << " | paused=" << (paused_.load() ? 1 : 0)
               << " frame_num=" << frame_num_
               << " | lidar_buf=" << (got_buf ? std::to_string(lidar_n) : std::string("lock"))
               << " imu_buf="   << (got_buf ? std::to_string(imu_n) : std::string("lock"))
               << " last_imu=" << (got_buf ? std::to_string(last_imu) : std::string("lock"))
               << " last_lidar=" << (got_buf ? std::to_string(last_lidar) : std::string("lock"))
               << " | dense_q=" << (dense_locked ? std::string("lock") : std::to_string(dense_n))
               << " dense_busy=" << (dense_busy ? 1 : 0)
               << " save_q=" << (save_locked ? std::string("lock") : std::to_string(save_n));
}


void SuperLIO::pauseProcessing(){
  paused_.store(true);

  // 停住 dense 链路（静默屏障）：等待队列排空且当前帧处理完毕，此后不再有后台线程写
  // point_map_，使随后的 saveMap() 可安全读/清地图点。等待期间不置 dense_paused_，
  // 以便 DenseThread 继续消费直至排空；主流程已由 paused_ 停住，不会再有新帧入队。
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  {
    std::unique_lock<std::mutex> lock(dense_mutex_);
    while((!dense_queue_.empty() || dense_busy_) &&
          std::chrono::steady_clock::now() < deadline){
      dense_cv_.wait_for(lock, std::chrono::milliseconds(5));
    }
    dense_paused_ = true;   // 排空后置停：暂停期间 DenseThread 不再消费
  }
  dense_cv_.notify_all();

  LOG(INFO) << YELLOW << " ---> [SuperLIO]: Processing paused" << RESET;
}


void SuperLIO::resumeProcessing(){
  {
    std::lock_guard<std::mutex> lock(dense_mutex_);
    dense_paused_ = false;
  }
  dense_cv_.notify_all();
  paused_.store(false);
  LOG(INFO) << GREEN << " ---> [SuperLIO]: Processing resumed" << RESET;
}


bool SuperLIO::isPaused() const {
  return paused_.load();
}


void SuperLIO::resetIMUIntegration(){
  if(kf_){
    kf_->ResetIMUIntegration();
    LOG(INFO) << GREEN << " ---> [SuperLIO]: IMU pre-integration reset" << RESET;
    // 单一收敛点：所有走到这里的重置都会让 odom 序列出现不连续，
    // 必须让下游（PX4 EKF2）知道，否则它只能靠创新门限反复拒绝 -> reset 风暴
    if(data_wrapper_){ data_wrapper_->notifyOdomReset("IMU pre-integration reset"); }
  }
}

} // namespace END.