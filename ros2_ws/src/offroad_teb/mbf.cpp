#include "controller.hpp"
#include <mbf_simple_core/simple_controller.h>
#include <mbf_simple_core/simple_planner.h>
#include <mbf_msgs/action/get_path.hpp>
#include <mbf_msgs/action/exe_path.hpp>
#include <global_planner/astar.h>
#include <global_planner/grid_path.h>
#include <global_planner/quadratic_calculator.h>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <yaml-cpp/yaml.h>
#include <nav_msgs/msg/path.hpp>
#include <nav2_msgs/msg/costmap.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/utils.h>

namespace offroad {
using Path = nav_msgs::msg::Path;
using Map = nav2_msgs::msg::Costmap;
using Stamped = geometry_msgs::msg::TwistStamped;
using Planning = mbf_msgs::action::GetPath::Result;
using Control = mbf_msgs::action::ExePath::Result;

// Hold a complete immutable scan while a planner or controller is running.
class MapInput {
  std::shared_ptr<Grid> current_;
  rclcpp::Subscription<Map>::SharedPtr subscription_;
 public:
  void subscribe(const rclcpp::Node::SharedPtr& node, const std::string& topic) {
    subscription_ = node->create_subscription<Map>(topic, rclcpp::QoS(1).transient_local(),
      [this](const Map& map) {
        const auto& m = map.metadata;
        if (map.header.frame_id != "odom" || m.size_x < 3 || m.size_y < 3 ||
            !(m.resolution > 0) || map.data.size() != size_t(m.size_x) * m.size_y) return;
        auto grid = std::make_shared<Grid>(m.size_x, m.size_y, m.resolution,
            m.origin.position.x, m.origin.position.y, 255);
        std::copy(map.data.begin(), map.data.end(), grid->getCharMap());
        std::atomic_store(&current_, grid);
      });
  }
  std::shared_ptr<Grid> get(const Pose& robot) {
    auto snapshot = std::atomic_load(&current_);
    if (!snapshot) return {};
    // MoveBaseGridMapLayer clears the filled padded footprint and eight neighbours.
    auto grid = std::make_shared<Grid>(*snapshot);
    const double yaw = tf2::getYaw(robot.pose.orientation);
    const double c = std::cos(yaw), s = std::sin(yaw);
    std::vector<nav2_costmap_2d::MapLocation> vertices, cells;
    for (auto [x,y] : {std::pair{-.96, -.61}, {-.96, .61}, {.96, .61}, {.96, -.61}}) {
      nav2_costmap_2d::MapLocation v;
      if (!grid->worldToMap(robot.pose.position.x + c*x - s*y,
                            robot.pose.position.y + s*x + c*y, v.x, v.y)) return grid;
      vertices.push_back(v);
    }
    grid->convexFillCells(vertices, cells);
    for (auto cell : cells)
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
          unsigned int x = cell.x + dx, y = cell.y + dy;
          if (x < grid->getSizeInCellsX() && y < grid->getSizeInCellsY()) grid->setCost(x, y, 0);
        }
    return grid;
  }
};

class GlobalPlanner : public mbf_simple_core::SimplePlanner {
  MapInput map_;
  bool unknown_;
  int lethal_, neutral_;
  float factor_;
  std::atomic<bool> canceled_{false};
  rclcpp::Publisher<Path>::SharedPtr publisher_;
 public:
  void initialize(std::string, const rclcpp::Node::SharedPtr& node) override {
    const auto config = YAML::LoadFile(ament_index_cpp::get_package_share_directory("offroad_teb")
                                      + "/astar_default.yaml")["GlobalPlanner"];
    if (config["use_dijkstra"].as<bool>() || !config["use_grid_path"].as<bool>() ||
        !config["use_quadratic"].as<bool>() || config["old_navfn_behavior"].as<bool>())
      throw std::runtime_error("Expected lidarsimtuned A* / GridPath");
    unknown_ = config["allow_unknown"].as<bool>();
    lethal_ = config["lethal_cost"].as<int>();
    neutral_ = config["neutral_cost"].as<int>();
    factor_ = config["cost_factor"].as<float>();
    map_.subscribe(node, "mbf_global_costmap");
    publisher_ = node->create_publisher<Path>("plan", 1);
  }
  bool cancel() override { canceled_ = true; return true; }
  uint32_t makePlan(const Pose& start, const Pose& goal, double, Plan& plan,
                    double& cost, std::string& message) override {
    plan.clear();
    cost = 0;
    canceled_ = false;
    auto grid = map_.get(start);
    if (!grid) { message = "Waiting for mbf_global_costmap"; return Planning::MAP_ERROR; }
    if (start.header.frame_id != "odom" || goal.header.frame_id != "odom") return Planning::TF_ERROR;
    unsigned int sx, sy, gx, gy;
    if (!grid->worldToMap(start.pose.position.x, start.pose.position.y, sx, sy)) return Planning::INVALID_START;
    if (!grid->worldToMap(goal.pose.position.x, goal.pose.position.y, gx, gy)) return Planning::INVALID_GOAL;
    const int width = grid->getSizeInCellsX(), height = grid->getSizeInCellsY();
    const double res = grid->getResolution();
    const double ox = grid->getOriginX(), oy = grid->getOriginY();
    // AStarExpansion and GridPath truncate coordinates to cell indices.
    // Use the cells actually validated above. Offset only on conversion back to world.
    if (sx < 1 || sy < 1 || sx+1 >= grid->getSizeInCellsX() || sy+1 >= grid->getSizeInCellsY())
      return Planning::INVALID_START;
    if (gx < 1 || gy < 1 || gx+1 >= grid->getSizeInCellsX() || gy+1 >= grid->getSizeInCellsY())
      return Planning::INVALID_GOAL;
    global_planner::QuadraticCalculator calculator(width, height);
    global_planner::AStarExpansion search(&calculator, width, height);
    global_planner::GridPath trace(&calculator);
    trace.setSize(width, height);
    search.setHasUnknown(unknown_);
    search.setLethalCost(lethal_);
    search.setNeutralCost(neutral_);
    search.setFactor(factor_);
    std::vector<unsigned char> costs(grid->getCharMap(), grid->getCharMap() + width*height);
    costs[sy*width+sx] = 0;
    for (int x = 0; x < width; ++x) costs[x] = costs[(height-1)*width+x] = 254;
    for (int y = 0; y < height; ++y) costs[y*width] = costs[(y+1)*width-1] = 254;
    std::vector<float> potential(width*height);
    std::vector<std::pair<float, float>> path_cells;
    const bool found = search.calculatePotentials(costs.data(), sx, sy, gx, gy,
                                                  width*height*2, potential.data());
    if (canceled_) return Planning::CANCELED;
    if (!found || !trace.getPath(potential.data(), sx, sy, gx, gy, path_cells) || path_cells.empty()) {
      message = "A* could not connect start and goal";
      message += found ? " (trace)" : " (expansion)";
      message += " start=" + std::to_string(sx) + "," + std::to_string(sy)
               + " goal=" + std::to_string(gx) + "," + std::to_string(gy)
               + " goal_cost=" + std::to_string(costs[gy*width+gx]);
      return Planning::NO_PATH_FOUND;
    }
    for (auto it = path_cells.rbegin(); it != path_cells.rend(); ++it) {
      Pose point = start;
      point.pose.position.x = ox + (it->first + .5) * res;
      point.pose.position.y = oy + (it->second + .5) * res;
      plan.push_back(point);
    }
    if (canceled_) { plan.clear(); return Planning::CANCELED; }
    plan.push_back(goal);
    for (size_t i = 1; i < plan.size(); ++i) {
      auto& a = plan[i-1].pose;
      const auto& b = plan[i].pose;
      double dx = b.position.x - a.position.x, dy = b.position.y - a.position.y;
      cost += std::hypot(dx, dy);
      tf2::Quaternion q;
      const auto& prev = plan[i > 1 ? i-2 : 0].pose.position;
      q.setRPY(0., 0., std::atan2(b.position.y - prev.y, b.position.x - prev.x));
      a.orientation = tf2::toMsg(q);
    }
    Path path;
    path.header = start.header;
    path.poses = plan;
    publisher_->publish(path);
    return Planning::SUCCESS;
  }
};

class TebLocalPlanner : public mbf_simple_core::SimpleController {
  MapInput map_;
  Controller controller_;
  rclcpp::Clock::SharedPtr oscillation_clock_;
  rclcpp::Subscription<Obstacles>::SharedPtr custom_;
  rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr callback_;
  std::map<std::string,std::string> keys_;
  std::mutex mutex_;
  rclcpp::Publisher<Path>::SharedPtr publisher_;
 public:
  void initialize(std::string, const std::shared_ptr<::TF>& tf, const rclcpp::Node::SharedPtr& node) override {
    map_.subscribe(node, "mbf_local_costmap");
    rcl_interfaces::msg::ParameterDescriptor clock_option;
    clock_option.read_only = true;
    const bool detector = node->declare_parameter<bool>("TebLocalPlannerROS.use_failure_detector", false, clock_option);
    const bool ros_time = node->declare_parameter<bool>("TebLocalPlannerROS.oscillation_ros_time", false, clock_option);
    if (detector) {
      // MBF 1.2.1 loads plugins before declaring controller_frequency.
      // Read its YAML override without declaring the server's parameter here.
      double frequency = 12.;  // bundled mbf.yaml
      const auto& overrides = node->get_node_parameters_interface()->get_parameter_overrides();
      if (node->has_parameter("controller_frequency"))
        frequency = node->get_parameter("controller_frequency").as_double();
      else if (auto it = overrides.find("controller_frequency"); it != overrides.end())
        frequency = it->second.get<double>();
      controller_.useFailureDetector(frequency);
      RCLCPP_INFO(node->get_logger(), "TEB FailureDetector enabled at %.3f Hz", frequency);
    }
    // The detector needs a running clock to expire its preference even for unstamped poses.
    if (ros_time || detector)
      oscillation_clock_ = node->get_clock();
    for (std::string key : {"max_vel_x", "max_vel_theta", "min_obstacle_dist", "weight_obstacle",
                            "weight_viapoint", "xy_goal_tolerance", "yaw_goal_tolerance",
                            "max_global_plan_lookahead_dist"}) {
      const auto name = "TebLocalPlannerROS." + key;
      keys_[name] = key;
      rcl_interfaces::msg::ParameterDescriptor descriptor;
      rcl_interfaces::msg::FloatingPointRange bounds;
      // TebLocalPlannerReconfigure.cfg ranges, with velocity increases capped by the profile.
      bounds.from_value = 0.;
      bounds.to_value = 1000.;
      if (key.rfind("max_vel_",0) == 0) {
        bounds.from_value = .01;
        bounds.to_value = controller_.parameter(key);
      } else if (key == "max_global_plan_lookahead_dist") bounds.to_value = 50.;
      else if (key == "min_obstacle_dist") bounds.to_value = 10.;
      else if (key == "xy_goal_tolerance" || key == "yaw_goal_tolerance") {
        bounds.from_value = .001;
        bounds.to_value = key == "xy_goal_tolerance" ? 10. : 3.2;
      }
      descriptor.floating_point_range.push_back(bounds);
      controller_.configure(key, node->declare_parameter<double>(name, controller_.parameter(key), descriptor));
    }
    callback_ = node->add_post_set_parameters_callback([this](const auto& params) {
      std::lock_guard lock(mutex_);
      for (const auto& p : params) {
        auto it = keys_.find(p.get_name());
        if (it != keys_.end()) controller_.configure(it->second, p.as_double());
      }
    });
    custom_ = node->create_subscription<Obstacles>("TebLocalPlannerROS/obstacles", 1,
      [this, tf, logger=node->get_logger()](Obstacles::UniquePtr msg) {
        try {
          if (!msg->obstacles.empty() && msg->header.frame_id != "odom") {
            auto transform = tf->lookupTransform("odom", msg->header.frame_id, tf2::TimePointZero);
            for (auto& ob : msg->obstacles)
              for (auto& p : ob.polygon.points) {
                geometry_msgs::msg::Point in, out;
                in.x = p.x; in.y = p.y; in.z = p.z;
                tf2::doTransform(in, out, transform);
                p.x = out.x; p.y = out.y; p.z = out.z;
              }
          }
          std::lock_guard lock(mutex_);
          controller_.custom(*msg);
        } catch (const tf2::TransformException& e) {
          RCLCPP_WARN(logger, "%s", e.what());
        }
      });
    publisher_ = node->create_publisher<Path>("teb_trajectory", 1);
  }
  // As in TebLocalPlannerROS, delegate stopping and cancellation to MBF.
  bool cancel() override { return false; }
  bool setPlan(const Plan& plan) override {
    std::lock_guard lock(mutex_);
    if (std::any_of(plan.begin(), plan.end(), [](const Pose& p) { return p.header.frame_id != "odom"; }))
      return false;
    return controller_.setPlan(plan);
  }
  bool isGoalReached(double, double) override {
    std::lock_guard lock(mutex_);
    return controller_.reached();
  }
  uint32_t computeVelocityCommands(const Pose& robot, const Stamped& velocity,
                                   Stamped& cmd, std::string& message) override {
    std::lock_guard lock(mutex_);
    cmd.header = robot.header;
    cmd.header.frame_id = "base_link";
    cmd.twist = Twist();
    auto grid = map_.get(robot);
    if (!grid) { message = "Waiting for mbf_local_costmap"; return Control::MAP_ERROR; }
    if (robot.header.frame_id != "odom") return Control::TF_ERROR;
    Path path;
    path.header = robot.header;
    try {
      std::optional<int64_t> now;
      if (oscillation_clock_) now = oscillation_clock_->now().nanoseconds();
      if (!controller_.compute(robot, velocity.twist, *grid, cmd.twist, path.poses, message, true, now))
        return Control::NO_VALID_CMD;
    } catch (const std::exception& e) {
      message = e.what();
      controller_.reset();
      return Control::INTERNAL_ERROR;
    }
    publisher_->publish(path);
    return Control::SUCCESS;
  }
};
}
PLUGINLIB_EXPORT_CLASS(offroad::GlobalPlanner, mbf_simple_core::SimplePlanner)
PLUGINLIB_EXPORT_CLASS(offroad::TebLocalPlanner, mbf_simple_core::SimpleController)
