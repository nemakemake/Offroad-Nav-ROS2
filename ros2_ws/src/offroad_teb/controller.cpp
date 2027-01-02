#include "controller.hpp"
#include "turn_preference.hpp"
#include <nav2_costmap_2d/cost_values.hpp>
#include <teb_local_planner/optimal_planner.h>
#include <teb_local_planner/recovery_behaviors.h>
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
  ObstContainer obstacles, custom;
  ViaPointContainer via;
  std::vector<geometry_msgs::msg::Point> footprint;
  double outer_radius = 0;
  Plan path;
  bool reached = false;
  TebOptimalPlanner planner;
  TurnPreference preference;
  bool use_detector = false;
  double last_infeasible = 0;
  int failures = 0;
  FailureDetector detector;
  Twist last_cmd;
  bool current_best = false;


  void configureBackupModes(int64_t now, const Twist& velocity) {
    // Preserve forced recovery by default. Both modes feed the same last command.
    if (!cfg.recovery.oscillation_recovery) return;
    double omega = cfg.robot.max_vel_theta;
    double limit = last_cmd.linear.x >= 0 ? cfg.robot.max_vel_x : cfg.robot.max_vel_x_backwards;
    if (cfg.robot.min_turning_radius != 0 && limit > 0)
      omega = std::max(omega, limit / std::abs(cfg.robot.min_turning_radius));
    detector.update(last_cmd, cfg.robot.max_vel_x, cfg.robot.max_vel_x_backwards, omega,
                    cfg.recovery.oscillation_v_eps, cfg.recovery.oscillation_omega_eps);
    const bool oscillating = use_detector ? detector.isOscillating() : true;
    const auto duration = std::llround(cfg.recovery.oscillation_recovery_min_duration * 1e9);
    if (preference.update(oscillating, now, duration, velocity.angular.z) && current_best) {
      const auto dir = preference.selected;
      planner.setPreferredTurningDir(dir == TurnPreference::Direction::left ? RotType::left :
                                     dir == TurnPreference::Direction::right ? RotType::right : RotType::none);
    }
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
    detector.setBufferLength(std::round(cfg.recovery.oscillation_filter_duration * 12.));
  }

  // The simulator supplies a common odom frame. Preserve the original first
  // local minimum, cumulative lookahead and three-segment circular mean.
  Plan localPlan(const Pose& robot, double radius) {
    auto squared = [&](const Pose& p) {
      const auto dx = robot.pose.position.x - p.pose.position.x;
      const auto dy = robot.pose.position.y - p.pose.position.y;
      return dx*dx + dy*dy;
    };
    const auto& tr = cfg.trajectory;
    auto first = std::find_if(path.begin(), path.end(), [&](const Pose& p) {
      return squared(p) < tr.global_plan_prune_distance * tr.global_plan_prune_distance;
    });
    if (first != path.end()) path.erase(path.begin(), first);
    size_t i = 0;
    double best = squared(path.front());
    for (size_t j = 1; j < path.size(); ++j) {
      const double d = squared(path[j]);
      if (best < .05 && d > best) break;
      if (d < best) { best = d; i = j; }
    }
    Plan local;
    double length = 0;
    while (i < path.size() && best <= radius * radius &&
           (tr.max_global_plan_lookahead_dist <= 0 || length <= tr.max_global_plan_lookahead_dist)) {
      local.push_back(path[i]);
      best = squared(path[i]);
      if (i > 0) length += distance_points2d(path[i-1].pose.position, path[i].pose.position);
      ++i;
    }
    // transformGlobalPlan injects the final goal if no sample was selected.
    if (local.empty()) {
      local.push_back(path.back());
      i = path.size();
    }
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
    // Keep Barakuda's exact guard. A contiguous window ending at global
    // index i-1 normally fails this test, even after an infeasible plan.
    int goal_idx = int(i) - 1;
    const auto now = rclcpp::Time(robot.header.stamp).seconds();
    if (cfg.recovery.shrink_horizon_backup && goal_idx < int(local.size()) - 1 &&
        (failures > 0 || now - last_infeasible < cfg.recovery.shrink_horizon_min_duration)) {
      int reduction = goal_idx / 2;
      if (failures > 9) reduction /= 2;
      int end = int(local.size()) - reduction - 1;
      if (end > 0 && goal_idx >= reduction) {
        i -= reduction;
        local.resize(end);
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

static double& setting(TebConfig& cfg, const std::string& key) {
  if (key == "max_vel_x") return cfg.robot.max_vel_x;
  if (key == "max_vel_theta") return cfg.robot.max_vel_theta;
  if (key == "min_obstacle_dist") return cfg.obstacles.min_obstacle_dist;
  if (key == "weight_obstacle") return cfg.optim.weight_obstacle;
  if (key == "weight_viapoint") return cfg.optim.weight_viapoint;
  if (key == "global_plan_viapoint_sep") return cfg.trajectory.global_plan_viapoint_sep;
  if (key == "xy_goal_tolerance") return cfg.goal_tolerance.xy_goal_tolerance;
  if (key == "yaw_goal_tolerance") return cfg.goal_tolerance.yaw_goal_tolerance;
  if (key == "max_global_plan_lookahead_dist") return cfg.trajectory.max_global_plan_lookahead_dist;
  throw std::invalid_argument(key);
}
double Controller::parameter(const std::string& key) { return setting(impl_->cfg, key); }
void Controller::configure(const std::string& key, double value) {
  setting(impl_->cfg, key) = value;
}

void Controller::custom(const Obstacles& msg) {
  ObstContainer next;
  for (const auto& ob : msg.obstacles) {
    const auto& pts = ob.polygon.points;
    if (pts.empty()) continue;
    auto xy = [](const auto& p) { return Eigen::Vector2d(p.x, p.y); };
    ObstaclePtr shape;
    if (pts.size() == 1 && ob.radius > 0)
      shape = boost::make_shared<CircularObstacle>(xy(pts.front()), ob.radius);
    else if (pts.size() == 1)
      shape = boost::make_shared<PointObstacle>(xy(pts.front()));
    else if (pts.size() == 2)
      shape = boost::make_shared<LineObstacle>(xy(pts.front()), xy(pts.back()));
    else {
      auto polygon = boost::make_shared<PolygonObstacle>();
      for (const auto& point : pts) polygon->pushBackVertex(xy(point));
      polygon->finalizePolygon();
      shape = polygon;
    }
    shape->setCentroidVelocity(ob.velocities, ob.orientation);
    next.push_back(shape);
  }
  impl_->custom.swap(next);
}
void Controller::useFailureDetector(double controller_frequency) {
  const double n = std::round(impl_->cfg.recovery.oscillation_filter_duration * controller_frequency);
  if (!std::isfinite(n) || n < 1 || n > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid failure detector window");
  impl_->detector.setBufferLength(static_cast<int>(n));
  impl_->use_detector = true;
}

bool Controller::detectedOscillation() const { return impl_->detector.isOscillating(); }

void Controller::reset() {
  impl_->planner.clearPlanner();
  impl_->detector.clear();
  impl_->failures = 0;
  impl_->last_infeasible = 0;
  impl_->last_cmd = Twist();
  impl_->current_best = false;
  impl_->planner.setPreferredTurningDir(RotType::none);
  impl_->preference = {};
  impl_->path.clear();
  impl_->reached = false;
}
bool Controller::setPlan(const Plan& path) {
  impl_->path = path;
  impl_->reached = false;
  return !path.empty();
}
bool Controller::reached() const { return impl_->reached; }

const char* Controller::preferredTurn() const {
  if (impl_->preference.selected == TurnPreference::Direction::left) return "left";
  if (impl_->preference.selected == TurnPreference::Direction::right) return "right";
  return "none";
}

bool Controller::compute(const Pose& robot, const Twist& velocity, Grid& grid,
    Twist& command, Plan& optimized, std::string& error, bool check_goal,
    std::optional<int64_t> oscillation_time_ns) {
  auto& state = *impl_;
  const auto& cfg = state.cfg;
  command = Twist();
  optimized.clear();
  auto fail = [&](const char* reason) {
    ++state.failures;
    state.last_infeasible = rclcpp::Time(robot.header.stamp).seconds();
    state.last_cmd = Twist();
    error = reason;
    state.planner.clearPlanner();
    return false;
  };
  if (state.path.empty()) return fail("No global path");
  // ROS 1 transformGlobalPlan uses the longer side of the current local grid.
  const double half_extent = .5 * std::max(grid.getSizeInCellsX(), grid.getSizeInCellsY())
                             * grid.getResolution();
  auto local = state.localPlan(robot, .85 * half_extent);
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
  // Do not retimestamp measurements, costmap checks or failure handling.
  const auto now = oscillation_time_ns ? *oscillation_time_ns : rclcpp::Time(robot.header.stamp).nanoseconds();
  state.configureBackupModes(now, velocity);
  state.current_best = false;
  state.updateObstacles(PoseSE2(robot.pose), grid, 15.);
  state.obstacles.insert(state.obstacles.end(), state.custom.begin(), state.custom.end());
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
  state.failures = 0;
  state.last_cmd = command;
  for (int i = 0; i < planner.teb().sizePoses(); ++i) {
    Pose pose;
    pose.header = robot.header;
    planner.teb().Pose(i).toPoseMsg(pose.pose);
    optimized.push_back(pose);
  }
  return true;
}
}
