
#include "lio/super_lio_reloc.h"

#include <algorithm>
#include <sys/resource.h>

#include <pcl/registration/icp.h>
#include <pcl/registration/ndt.h>
#include <pcl/kdtree/kdtree_flann.h>


using namespace BASIC;

namespace {

inline void transformPointCloudRt(const pcl::PointCloud<pcl::PointXYZI>& src,
                                   pcl::PointCloud<pcl::PointXYZI>& dst,
                                   const Eigen::Matrix3f& R,
                                   const Eigen::Vector3f& t) {
  dst.resize(src.size());
  const float* r0 = R.data();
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

} // anonymous namespace

namespace LI2Sup{

inline bool calc_plane_coeff(const int N, const std::array<V3, 8>& points, std::array<double, 4>& abcd)
{
  // K=5→8 后 N 取值 4..8：固定 8×3 缓冲 + topLeftCorner(N)，
  // 与原 super_lio.cpp 中的同名函数保持一致（当前无调用点）。
  Eigen::Matrix<double, 8, 3> A = Eigen::Matrix<double, 8, 3>::Zero();
  Eigen::Matrix<double, 8, 1> b = Eigen::Matrix<double, 8, 1>::Zero();
  for (int j = 0; j < N; j++) {
    A.row(j) = points[j].cast<double>();
    b(j) = -1.0;
  }
  Eigen::Vector3d normvec = A.topLeftCorner(N, 3).colPivHouseholderQr().solve(b.head(N));

  double n = normvec.norm();
  if (n < 1e-6f) return false;

  abcd[3] = 1.0 / n;
  normvec *= abcd[3];
  abcd[0] = normvec[0];
  abcd[1] = normvec[1];
  abcd[2] = normvec[2];
  
  for (int i = 0; i < N; ++i) {
    const V3& p = points[i];
    auto dist = abcd[0] * p(0) + abcd[1] * p(1) + abcd[2] * p(2) + abcd[3];
    if (std::abs(dist) > 0.1) return false;
  }
  return true;
}


inline bool compute_error(
  const std::array<double, 4>& abcd, const V3& point, 
  const float length, scalar& error)
{
  error = abcd[0] * point[0] + abcd[1] * point[1] + abcd[2] * point[2] + abcd[3];
  return length > 81 * error * error;
}


void SuperLIOReLoc::init(){
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, g_ivox_capacity}));
  kf_.reset(new ESKF());
  data_wrapper_->setESKF(kf_);
  
  scan_undistort_full_.reset(new PointCloudType());
  ds_undistort_.reset(new PointCloudType());
  point_map_.reset(new PointCloudType());
  init_obs_data_.reset(new PointCloudType());
  
  points_world_v3_.reserve(21000);
  abcd_vec_.resize(20000);
  effect_knn_idxs_.resize(20000);
  voxel_grid_fliter_.setLeafSize(g_voxel_fliter_size);

  LOG(INFO) << GREEN << " ---> [SuperLIO]: initialized." << RESET;

  auto start_time = std::chrono::high_resolution_clock::now();
  SuperLIOReLoc::map_init();
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
  LOG(INFO) << GREEN << " ---> [SuperLIO]: Map init success. Time: " << duration.count() << " ms." << RESET;

  state_fn_ = &SuperLIOReLoc::stateWaitKFInit;
}


bool SuperLIOReLoc::map_init(){
  static bool pcd_loaded = false;
  if(pcd_loaded) return true;

  std::string map_dir = g_save_map_dir;
  if (!map_dir.empty() && map_dir[0] != '/') {
    map_dir = g_root_dir + map_dir;
  }
  std::string map_name = map_dir + "/" + g_map_name;
  if(pcl::io::loadPCDFile<PointType>(map_name, *point_map_) == -1){
    LOG(ERROR) << RED << " ---> Load map failed. File: " << map_name << RESET;
    return false;
  }

  std::vector<int> useless_indices;
  pcl::removeNaNFromPointCloud(*point_map_, *point_map_, useless_indices);

  VV3 point_map_v3;
  point_map_v3.reserve(point_map_->size());
  for(const auto& point: *point_map_){
    V3 pt(point.x, point.y, point.z);
    point_map_v3.push_back(pt);
  }

  ivox_->insert(point_map_v3);

  LOG(INFO) << GREEN << " ---> Load map success. File: " << map_name << RESET;
  LOG(INFO) << GREEN << " ---> Map size: " << point_map_->size() << RESET;
  ivox_->printInfo();

  pcd_loaded = true;

  data_wrapper_->set_global_map(point_map_);
  data_wrapper_->set_initial_data(re_init_pose_, flg_get_init_guess_);
  return true;
}


bool SuperLIOReLoc::kf_init(){
  const int need_init_frames = 10;

  /// get init guess from ROS topic.
  if(flg_get_init_guess_){
    resetInitIMUAccumulator();
    reloc_init_frame_count_ = 0;
    init_obs_data_->clear();
    flg_get_init_guess_ = false;
    return false;
  }

  CloudPtr point_cloud_pcl = CloudPtr(new PointCloudType());
  for(std::size_t i = 0; i < measures_.lidar.pc->size(); i++){
    auto p = measures_.lidar.pc->points[i];
    PointType point;
    point.x = p.x;
    point.y = p.y;
    point.z = p.z;
    point.intensity = p.intensity;
    point_cloud_pcl->points.push_back(point);
  }

  if(reloc_init_frame_count_ < need_init_frames){
    *init_obs_data_ += *point_cloud_pcl;
  }
  ++reloc_init_frame_count_;

  const int target_samples = std::max(1, g_kf_init_imu_samples);
  if(!accumulateInitIMU(measures_.imu, target_samples)){
    return false;
  }

  if(reloc_init_frame_count_ < need_init_frames){
    return false;
  }

  const V3 mean_gyro = initGyroMean();
  const V3 mean_acce = initAccelMean();
  if(mean_acce.norm() < 1e-3){
    LOG(ERROR) << RED << " ---> [RelocInitIMU] near-zero acceleration norm="
               << mean_acce.norm() << "; resetting fixed window" << RESET;
    resetInitIMUAccumulator();
    reloc_init_frame_count_ = 0;
    init_obs_data_->clear();
    return false;
  }
  const V3 gyro_std = initGyroStd();

  LOG(INFO) << YELLOW << " ---> INIT start... obs_data size: " << init_obs_data_->size() << " target size: " << point_map_->size() << RESET;

  V3 gravity = - mean_acce * g_gravity_norm / mean_acce.norm();
  V3 ref_gravity(0, 0, - g_gravity_norm);
  M3 init_rot = Quat::FromTwoVectors(gravity, ref_gravity).toRotationMatrix();
  V3 n = init_rot.col(0);
  double yaw = atan2(n(1), n(0));

  M3 R_yaw_inv = Eigen::AngleAxis<scalar>(-yaw, V3::UnitZ()).toRotationMatrix(); 
  M3 rot = R_yaw_inv * init_rot;

  M3 init_guess_R_ = re_init_pose_.R_ * rot;
  V3 init_guess_t_ = re_init_pose_.t_;
  M4 init_guess_T = M4::Identity();
  init_guess_T.block<3, 3>(0, 0) = init_guess_R_;
  init_guess_T.block<3, 1>(0, 3) = init_guess_t_;


  pcl::PointCloud<pcl::PointXYZI>::Ptr tmp_src(new pcl::PointCloud<pcl::PointXYZI>());
  *tmp_src = *init_obs_data_;

  pcl::NormalDistributionsTransform<pcl::PointXYZI, pcl::PointXYZI> ndt;
  ndt.setTransformationEpsilon(1e-4);
  ndt.setEuclideanFitnessEpsilon(1e-4);
  ndt.setMaximumIterations(25);
  ndt.setResolution(1.0);
  ndt.setInputTarget(point_map_);

  pcl::IterativeClosestPoint<pcl::PointXYZI, pcl::PointXYZI> icp;
  icp.setMaxCorrespondenceDistance(4.0);
  icp.setMaximumIterations(40);
  icp.setTransformationEpsilon(1e-4);
  icp.setEuclideanFitnessEpsilon(1e-4);
  icp.setRANSACIterations(0);
  icp.setInputTarget(point_map_);

  ndt.setInputSource(tmp_src);
  icp.setInputSource(tmp_src);

  pcl::PointCloud<pcl::PointXYZI>::Ptr unused_result(new pcl::PointCloud<pcl::PointXYZI>());
  ndt.align(*unused_result, init_guess_T.matrix().cast<float>());
  icp.align(*unused_result, ndt.getFinalTransformation());

  if (icp.hasConverged() == false || icp.getFitnessScore() > 1.5)
  // if (icp.hasConverged() == false)
  {
    /// reset init state.
    resetInitIMUAccumulator();
    reloc_init_frame_count_ = 0;
    init_obs_data_->clear();
    LOG(INFO) << RED << " ---> Global ICP Converged Fail! FitnessScore: " << icp.getFitnessScore() << RESET;
    return false;
  } else{
    init_guess_T = icp.getFinalTransformation().cast<scalar>();
    LOG(INFO) << GREEN << " ---> Global ICP Converged Succeed! FitnessScore: " << icp.getFitnessScore() << RESET;
  }

  LOG(INFO) << GREEN << "\n" << init_guess_T << RESET;

  ESKF::Options options;
  options.gyro_var_ = g_imu_ng;
  options.acce_var_ = g_imu_na;
  options.bias_gyro_var_ = g_imu_nbg;
  options.bias_acce_var_ = g_imu_nba;
  options.num_iterations_ = g_kf_max_iterations;
  options.quit_eps_ = g_kf_quit_eps;
  options.gravity_obs_en_ = g_gravity_obs_en;
  options.acc_max_ = g_acc_max;
  options.acc_lpf_tau_ = g_acc_lpf_tau;
  options.gravity_sigma_ = g_gravity_sigma;

  float imu_scale = g_gravity_norm / mean_acce.norm();
  const V3 bg0 = selectInitialGyroBias(mean_gyro, gyro_std);
  kf_->SetInitialConditions(options, bg0, V3::Zero(), imu_scale, ref_gravity);
  auto state = kf_->GetSysState();
  /// The horizontal initial state of the imu in the robot coordinate system.
  state.R = SO3(init_guess_T.block<3, 3>(0, 0));
  state.p = init_guess_T.block<3, 1>(0, 3);
  state.timestamp = -1.0;
  kf_->SetX(state);
  sys_init_pose_ = kf_->GetSE3();
  // 重定位完成：odom 世界系被搬到先验位姿上，是一次不连续跳变。
  // 不声明重置的话 PX4 EKF2 只会把这帧当成巨大创新去硬拒 -> 本次事故里的
  // reset 风暴（xy_reset_counter 涨到 145）就是这种"无信号只能猜"的表现。
  if(data_wrapper_){ data_wrapper_->notifyOdomReset("reloc: kf_init (re-localized)"); }

  {
    point_map_->clear();
    point_map_.reset(new PointCloudType());
    init_obs_data_->clear();
    init_obs_data_ = nullptr;
    data_wrapper_->set_initial_data(re_init_pose_, flg_get_init_guess_, true);
  }
  resetInitIMUAccumulator();
  reloc_init_frame_count_ = 0;

  return true;
}


void SuperLIOReLoc::UpdateMap(bool write) {
  if(g_update_map){
    static int __update_delay = 100;
    if(__update_delay > 0){
      __update_delay--;
      std::cout << "Update map Delay: " << 100 - __update_delay << " %" << std::endl;
      return;
    }
  }

  const size_t ptsize = ds_undistort_->size();
  if (ptsize == 0) return;
  
  last_pose_ = kf_->GetSE3();
  points_world_v3_.resize(ptsize);
  
  const auto R = last_pose_.R_;
  const auto t = last_pose_.t_;
  
  for (size_t i = 0; i < ptsize; ++i) {
    const auto& pt = points_body_v3_[i];
    points_world_v3_[i] = R * pt + t;
  }
  
  if (write) ivox_->insert(points_world_v3_);

}


void SuperLIOReLoc::Output() {
  auto state = kf_->GetNavState();
  data_wrapper_->pub_odom(state);  

  const Eigen::Matrix3f Rf = state.R.R_.cast<float>();
  const Eigen::Vector3f tf = state.p.cast<float>();

  CloudPtr world_pc(new PointCloudType());
  CloudPtr body_pc(new PointCloudType());
  
  if(g_visual_map){
    static int count = -1;
    count++;
    if(count % g_pub_step == 0){
      count = 0;
      if(g_visual_dense){
        transformPointCloudRt(*scan_undistort_full_, *world_pc, Rf, tf);
        data_wrapper_->pub_cloud_world(world_pc, state.timestamp);
      }else{
        transformPointCloudRt(*ds_undistort_, *world_pc, Rf, tf);
        data_wrapper_->pub_cloud_world(world_pc, state.timestamp);
      }
    }
  }

  if(g_visual_map_body){
    static int count_body = -1;
    count_body++;
    if(count_body % g_pub_step == 0){
      count_body = 0;
      if(g_visual_dense_body){
        *body_pc = *scan_undistort_full_;
        data_wrapper_->pub_cloud_body(body_pc, state.timestamp);
      }else{
        *body_pc = *ds_undistort_;
        data_wrapper_->pub_cloud_body(body_pc, state.timestamp);
      }
    }
  }

}


} // namespace END.