#pragma once
#include <boost/thread.hpp>
#include <boost/make_shared.hpp>
#include <geometry_msgs/msg/polygon.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/quaternion_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance.hpp>
#include <nav_msgs/msg/path.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.h>
#include <rcutils/logging_macros.h>
#include <stdexcept>

#define ROS_ASSERT_MSG(condition, ...) do { if (!(condition)) { RCUTILS_LOG_ERROR(__VA_ARGS__); throw std::runtime_error(#condition); } } while (false)
#define ROS_ASSERT(condition) ROS_ASSERT_MSG(condition, "%s", #condition)
#define ROS_DEBUG RCUTILS_LOG_DEBUG
#define ROS_DEBUG_COND(condition, ...) do { if (condition) RCUTILS_LOG_DEBUG(__VA_ARGS__); } while (false)
#define ROS_WARN RCUTILS_LOG_WARN
#define ROS_WARN_ONCE RCUTILS_LOG_WARN_ONCE
#define ROS_ERROR RCUTILS_LOG_ERROR
#define ROS_INFO RCUTILS_LOG_INFO
#define ROS_DEPRECATED [[deprecated]]

namespace offroad {
inline geometry_msgs::msg::Quaternion quaternion(double yaw) {
  tf2::Quaternion q;
  q.setRPY(0., 0., yaw);
  return tf2::toMsg(q);
}

struct TrajectoryPoint {
  geometry_msgs::msg::Pose pose;
  geometry_msgs::msg::Twist velocity;
  double time_from_start;
};

struct CollisionModel {
  virtual ~CollisionModel() = default;
  virtual double footprintCost(double x, double y, double yaw,
    const std::vector<geometry_msgs::msg::Point>& footprint, double, double) = 0;
};
}

namespace offroad {
inline double average_angle(double a, double b) {
  return std::atan2(std::sin(a) + std::sin(b), std::cos(a) + std::cos(b));
}
inline int sign(double x) { return (x > 0) - (x < 0); }
}
