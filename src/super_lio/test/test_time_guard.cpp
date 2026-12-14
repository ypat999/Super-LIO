#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "lio/super_lio.h"

namespace LI2Sup {
namespace {

class TestableSuperLIO : public SuperLIO {
 public:
  using SuperLIO::undistortCloud;

  TestableSuperLIO() {
    // 与 livox_360_drone_build.yaml 的 blind=0.5、maxrange=100 一致。
    g_blind2 = 0.25f;
    g_maxrange2 = 10000.0f;
  }
};

DynamicState makeState(double time) {
  DynamicState state;
  state.time = time;
  state.R = BASIC::M3::Identity();
  state.p = BASIC::V3::Zero();
  state.v = BASIC::V3::Zero();
  state.w = BASIC::V3::Zero();
  state.a = BASIC::V3::Zero();
  return state;
}

pcl::PointCloud<PointXTZIT>::Ptr makeCloud(
    const std::vector<double>& offsets, double x = 0.0, double y = 5.0, double z = 0.0) {
  auto cloud = std::make_shared<pcl::PointCloud<PointXTZIT>>();
  for (size_t i = 0; i < offsets.size(); ++i) {
    cloud->emplace_back(x, y, z, static_cast<float>(7 + i), offsets[i]);
  }
  return cloud;
}

TEST(ESKFResetTimeTest, ResetKeepsRosEpochAndReanchorsFirstImu) {
  ESKF eskf;
  eskf.init_ = true;
  const double t0 = 1.797235075e9;
  eskf.SetX(SysState(t0));
  ASSERT_DOUBLE_EQ(eskf.GetTime(), t0);

  eskf.ResetIMUIntegration();
  EXPECT_DOUBLE_EQ(eskf.GetTime(), t0);

  IMUData imu;
  imu.secs = t0 + 0.005;
  EXPECT_FALSE(eskf.Predict(imu, 0.05));
  EXPECT_DOUBLE_EQ(eskf.GetTime(), t0 + 0.005);

  // Propagation_Undistort() 在首个状态之后会把观测末尾设为雷达 end_time。
  eskf.SetObsTime(t0 + 0.020);
  imu.secs = t0 + 0.010;
  EXPECT_TRUE(eskf.Predict(imu, 0.05));
  EXPECT_NEAR(eskf.GetTime(), t0 + 0.010, 1e-9);
}

TEST(UndistortTimeGuardTest, RejectsHugeResetIntervalAndKeepsFollowingValidPoints) {
  TestableSuperLIO lio;
  const double t0 = 1.797235075e9;

  // 复现 reset 后首个 DynamicState.time=0、后续状态为 ROS 纪元的区间。
  std::vector<DynamicState> states{
      makeState(0.0),
      makeState(t0),
      makeState(t0 + 0.005),
      makeState(t0 + 0.010),
  };
  std::vector<BASIC::V3> gyro(states.size() - 1, BASIC::V3(0.01, 0.0, 0.0));

  // 第一个点位于无效的 [0, t0] 大区间；后两个分别位于正常区间。
  auto raw = makeCloud({-0.001, 0.002, 0.007});
  BASIC::CloudPtr out(new BASIC::PointCloudType());
  lio.undistortCloud(raw, states, gyro, t0, BASIC::SE3(), out);

  ASSERT_EQ(out->size(), 2u);
  for (const auto& pt : out->points) {
    EXPECT_TRUE(std::isfinite(pt.x));
    EXPECT_TRUE(std::isfinite(pt.y));
    EXPECT_TRUE(std::isfinite(pt.z));
    EXPECT_LT(std::fabs(pt.x), 100.0);
    EXPECT_LT(std::fabs(pt.y), 100.0);
    EXPECT_LT(std::fabs(pt.z), 100.0);
  }
}

TEST(UndistortTimeGuardTest, AcceptsNormalIntervalAndRejectsFuturePoint) {
  TestableSuperLIO lio;
  const double t0 = 1.797235075e9;
  std::vector<DynamicState> states{
      makeState(t0), makeState(t0 + 0.005), makeState(t0 + 0.010)};
  std::vector<BASIC::V3> gyro(states.size() - 1, BASIC::V3::Zero());

  auto raw = makeCloud({0.002, 0.100});
  BASIC::CloudPtr out(new BASIC::PointCloudType());
  lio.undistortCloud(raw, states, gyro, t0, BASIC::SE3(), out);

  ASSERT_EQ(out->size(), 1u);
  EXPECT_FLOAT_EQ(out->points[0].x, 0.0f);
  EXPECT_FLOAT_EQ(out->points[0].y, 5.0f);
  EXPECT_FLOAT_EQ(out->points[0].z, 0.0f);
}

}  // namespace
}  // namespace LI2Sup
