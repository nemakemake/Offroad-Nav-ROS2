#pragma once
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav2_costmap_2d/costmap_2d.hpp>
#include <memory>
#include <optional>
#include <cstdint>
#include <costmap_converter_msgs/msg/obstacle_array_msg.hpp>

namespace offroad {
using Pose = geometry_msgs::msg::PoseStamped;
using Twist = geometry_msgs::msg::Twist;
using Plan = std::vector<Pose>;
using Grid = nav2_costmap_2d::Costmap2D;

using Obstacles = costmap_converter_msgs::msg::ObstacleArrayMsg;
class Controller {
 public:
  Controller();
  ~Controller();
  void reset();
  void useFailureDetector(double controller_frequency);
  bool detectedOscillation() const;
  void custom(const Obstacles& msg);
  double parameter(const std::string& key);
  void configure(const std::string& key, double value);
  bool setPlan(const Plan& plan);
  bool reached() const;
  // Selected by recovery. The optimizer receives it only with a previous best plan.
  const char* preferredTurn() const;
  bool compute(const Pose& robot, const Twist& velocity, Grid& grid, Twist& command,
               Plan& optimized, std::string& error, bool check_goal,
               std::optional<int64_t> oscillation_time_ns = std::nullopt);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
