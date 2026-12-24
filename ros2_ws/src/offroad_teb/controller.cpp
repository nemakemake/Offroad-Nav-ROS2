#include "controller.hpp"
#include <nav2_costmap_2d/cost_values.hpp>
#include <teb_local_planner/optimal_planner.h>
#include <nav2_costmap_2d/footprint_collision_checker.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <yaml-cpp/yaml.h>

namespace offroad {
using namespace teb_local_planner;

template<typename T>
void load_param(const YAML::Node& params, const char* key, T& value) {
  if (params[key]) value = params[key].as<T>();
}

struct FootprintCheck : CollisionModel {
  nav2_costmap_2d::FootprintCollisionChecker<Grid*> checker;
  explicit FootprintCheck(Grid& grid) : checker(&grid) {}
  double footprintCost(double x, double y, double yaw,
      const std::vector<geometry_msgs::msg::Point>& polygon, double, double) override {
    const double cost = checker.footprintCostAtPose(x, y, yaw, polygon);
    return cost == nav2_costmap_2d::LETHAL_OBSTACLE ? -1. : cost;
  }
};

struct Controller::Impl {
  TebConfig cfg;
  ObstContainer obstacles;
  ViaPointContainer via;
  std::vector<geometry_msgs::msg::Point> footprint;
  double outer_radius = 0;
  Plan path;
  bool reached = false;
  TebOptimalPlanner planner;
  double last_oscillation = 0;
  bool current_best = false;
  RotType preferred = RotType::none;

  void configureBackupModes(double now, const Twist& velocity) {
    // Barakuda explicitly forces oscillating=true. current_best_ exists only
    // after a valid command. Keep the original duration check on every cycle.
    if (!cfg.recovery.oscillation_recovery) return;
    if (now - last_oscillation >= cfg.recovery.oscillation_recovery_min_duration)
      preferred = velocity.angular.z > 0 ? RotType::left : RotType::right;
    last_oscillation = now;
    if (current_best) planner.setPreferredTurningDir(preferred);
  }

  Impl() {
    const auto file = ament_index_cpp::get_package_share_directory("offroad_teb") + "/teb_default.yaml";
    auto params = YAML::LoadFile(file)["TebLocalPlannerROS"];
    // The legacy config declares autosize as double and chi-squared as int.
    params["teb_autosize"] = params["teb_autosize"].as<bool>() ? 1.0 : 0.0;
    params["visualize_with_time_as_z_axis_scale"] = params["visualize_with_time_as_z_axis_scale"].as<bool>() ? 1.0 : 0.0;
    params["divergence_detection"] = params["divergence_detection_enable"].as<bool>();
    params["divergence_detection_max_chi_squared"] =
      static_cast<int>(params["divergence_detection_max_chi_squared"].as<double>());
    #include "parameters.inc"
    if (cfg.layers_max_vel.size() != 1 || cfg.robot.max_vel_y != 0 ||
        cfg.robot.cmd_angle_instead_rotvel || cfg.robot.use_proportional_saturation ||
        params["footprint_model"]["type"].as<std::string>() != "polygon") {
      throw std::runtime_error("Expected lidarsimtuned single-layer differential drive");
    }
    cfg.robot.max_vel_x = cfg.layers_max_vel.front();
    // Reproduce the initial ROS 1 dynamic_reconfigure callback order.
    #include "initial_callback.inc"
    if (cfg.robot.max_vel_trans == 0) cfg.robot.max_vel_trans = cfg.robot.max_vel_x;
    Point2dContainer polygon;
    for (const auto& pair : params["footprint_model"]["vertices"]) {
      geometry_msgs::msg::Point point;
      point.x = pair[0].as<double>();
      point.y = pair[1].as<double>();
      polygon.emplace_back(point.x, point.y);
      // costmap_local.yaml pads the collision polygon, not the optimizer model.
      point.x += std::copysign(.01, point.x);
      point.y += std::copysign(.01, point.y);
      footprint.push_back(point);
      outer_radius = std::max(outer_radius, std::hypot(point.x, point.y));
    }
    if (polygon.size() < 3) throw std::runtime_error("Invalid TEB footprint");
    cfg.robot_model = boost::make_shared<PolygonRobotFootprint>(polygon);
    planner.initialize(cfg, &obstacles, &via);
  }

  // The simulator supplies a common odom frame. Preserve the original first
  // local minimum, cumulative lookahead and three-segment circular mean.
  Plan localPlan(const Pose& robot, double radius) {
    auto distance = [&](const Pose& p) {
      return distance_points2d(robot.pose.position, p.pose.position);
    };
    const auto& tr = cfg.trajectory;
    auto first = std::find_if(path.begin(), path.end(), [&](const Pose& p) {
      return distance(p) < tr.global_plan_prune_distance;
    });
    if (first != path.end()) path.erase(path.begin(), first);
    size_t i = 0;
    double best = distance(path.front());
    for (size_t j = 1; j < path.size(); ++j) {
      const double d = distance(path[j]);
      if (best * best < .05 && d > best) break;
      if (d < best) { best = d; i = j; }
    }
    Plan local;
    double length = 0;
    while (i < path.size() && best <= radius &&
           (tr.max_global_plan_lookahead_dist <= 0 || length <= tr.max_global_plan_lookahead_dist)) {
      local.push_back(path[i]);
      best = distance(path[i]);
      if (i > 0) length += distance_points2d(path[i-1].pose.position, path[i].pose.position);
      ++i;
    }
    if (local.empty()) return local;
    via.clear();
    if (tr.global_plan_viapoint_sep > 0) {
      size_t previous = 0;
      for (size_t j = 1; j < local.size(); ++j) {
        const auto& point = local[j].pose.position;
        if (distance_points2d(local[previous].pose.position, point) < tr.global_plan_viapoint_sep) continue;
        via.emplace_back(point.x, point.y);
        previous = j;
      }
    }
    if (tr.global_plan_overwrite_orientation) {
      if (i + 3 >= path.size()) local.back().pose.orientation = path.back().pose.orientation;
      else {
        std::vector<double> angles;
        for (size_t j = i; j < i + 3; ++j) {
          const auto& a = path[j-1].pose.position;
          const auto& b = path[j].pose.position;
          angles.push_back(std::atan2(b.y - a.y, b.x - a.x));
        }
        local.back().pose.orientation = quaternion(average_angles(angles));
      }
    }
    if (local.size() == 1) local.insert(local.begin(), robot);
    local.front() = robot;
    return local;
  }

  void updateObstacles(const PoseSE2& robot, Grid& grid, double radius) {
    obstacles.clear();
    if (!cfg.obstacles.include_costmap_obstacles) return;
    unsigned int mx, my;
    if (!grid.worldToMap(robot.x(), robot.y(), mx, my)) return;
    const int cells = std::ceil(radius / grid.getResolution());
    const int end_x = std::min<int>(grid.getSizeInCellsX()-1, int(mx)+cells);
    const int end_y = std::min<int>(grid.getSizeInCellsY()-1, int(my)+cells);
    for (int x = std::max(0, int(mx)-cells); x < end_x; ++x) {
      for (int y = std::max(0, int(my)-cells); y < end_y; ++y) {
        if (grid.getCost(x, y) != nav2_costmap_2d::LETHAL_OBSTACLE) continue;
        Eigen::Vector2d point;
        grid.mapToWorld(x, y, point.x(), point.y());
        const auto direction = point - robot.position();
        if (direction.dot(robot.orientationUnitVec()) < 0 &&
            direction.norm() > cfg.obstacles.costmap_obstacles_behind_robot_dist) continue;
        obstacles.push_back(boost::make_shared<PointObstacle>(point));
      }
    }
  }
};

Controller::Controller() : impl_(std::make_unique<Impl>()) {}
Controller::~Controller() = default;
void Controller::reset() {
  impl_->planner.clearPlanner();
  impl_->current_best = false;
  impl_->planner.setPreferredTurningDir(RotType::none);
  impl_->preferred = RotType::none;
  impl_->last_oscillation = 0;
  impl_->path.clear();
  impl_->reached = false;
}
bool Controller::setPlan(const Plan& path) {
  impl_->path = path;
  impl_->reached = false;
  return !path.empty();
}
bool Controller::reached() const { return impl_->reached; }

bool Controller::compute(const Pose& robot, const Twist& velocity, Grid& grid,
    Twist& command, Plan& optimized, std::string& error, bool check_goal) {
  auto& state = *impl_;
  const auto& cfg = state.cfg;
  command = Twist();
  optimized.clear();
  auto fail = [&](const char* reason) {
    error = reason;
    state.planner.clearPlanner();
    return false;
  };
  if (state.path.empty()) return fail("No global path");
  auto local = state.localPlan(robot, .85 * 15.);
  if (local.empty()) return fail("Path outside local costmap");
  const auto& tolerance = cfg.goal_tolerance;
  const auto& goal = state.path.back().pose;
  const double yaw_error = g2o::normalize_theta(tf2::getYaw(goal.orientation) - tf2::getYaw(robot.pose.orientation));
  const bool stopped = std::abs(velocity.linear.x) <= tolerance.trans_stopped_vel &&
      std::abs(velocity.linear.y) <= tolerance.trans_stopped_vel &&
      std::abs(velocity.angular.z) <= tolerance.theta_stopped_vel;
  if (check_goal && distance_points2d(goal.position, robot.pose.position) < tolerance.xy_goal_tolerance &&
      std::abs(yaw_error) < tolerance.yaw_goal_tolerance &&
      (!tolerance.complete_global_plan || state.via.empty()) && (stopped || tolerance.free_goal_vel)) {
    state.reached = true;
    state.planner.clearPlanner();
    return true;
  }
  state.configureBackupModes(rclcpp::Time(robot.header.stamp).seconds(), velocity);
  state.current_best = false;
  state.updateObstacles(PoseSE2(robot.pose), grid, 15.);
  auto& planner = state.planner;
  if (!planner.plan(local, &velocity, tolerance.free_goal_vel) || planner.hasDiverged())
    return fail("TEB optimization failed or diverged");
  FootprintCheck collision(grid);
  if (!planner.isTrajectoryFeasible(&collision, state.footprint, cfg.robot_model->getInscribedRadius(),
      state.outer_radius, cfg.trajectory.feasibility_check_no_poses,
      cfg.trajectory.feasibility_check_lookahead_distance)) return fail("Infeasible TEB footprint");
  double vx, vy, omega;
  if (!planner.getVelocityCommand(vx, vy, omega, cfg.trajectory.control_look_ahead_poses) ||
      !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(omega)) return fail("Invalid TEB velocity");
  if (!(planner.getCurrentCost() < std::numeric_limits<double>::max()))
    return fail("No selectable TEB trajectory");
  state.current_best = true;
  command.linear.x = std::clamp(vx, -cfg.robot.max_vel_x_backwards, cfg.robot.max_vel_x);
  command.angular.z = std::clamp(omega, -cfg.robot.max_vel_theta, cfg.robot.max_vel_theta);
  for (int i = 0; i < planner.teb().sizePoses(); ++i) {
    Pose pose;
    pose.header = robot.header;
    planner.teb().Pose(i).toPoseMsg(pose.pose);
    optimized.push_back(pose);
  }
  return true;
}
}
