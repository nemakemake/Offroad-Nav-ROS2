// Read an offline plan, fixed local costmap and controller input sequence.
// No ROS graph, publishers or velocity output to the robot.
#include "../controller.hpp"
#include <iostream>
#include <cmath>
#include <iomanip>

using namespace offroad;

Pose read_pose() {
  Pose p;
  auto& v = p.pose.position;
  auto& q = p.pose.orientation;
  std::cin >> v.x >> v.y >> q.x >> q.y >> q.z >> q.w;
  return p;
}

int main(int argc, char** argv) {
  const bool detector = argc == 6 && std::string(argv[5]) == "--detector";
  const bool timed = detector || (argc == 6 && std::string(argv[5]) == "--timed");
  if (argc < 2 || (argc > 5 && !timed)) return 2;
  const double dt = argc >= 3 ? std::stod(argv[2]) : 0.;
  if (!std::isfinite(dt) || dt < 0 || dt > .2) return 2;
  Controller controller;
  if (detector) controller.useFailureDetector(12.);
  controller.configure("weight_viapoint", std::stod(argv[1]));
  if (argc >= 4) controller.configure("max_global_plan_lookahead_dist", std::stod(argv[3]));
  if (argc >= 5) controller.configure("global_plan_viapoint_sep", std::stod(argv[4]));
  std::cin.exceptions(std::ios::badbit | std::ios::failbit);
  int n, width, height, count;
  double x, y, resolution;
  std::cin >> n >> width >> height >> resolution >> x >> y >> count;
  if (width != 200 || height != 200 || n < 2 || n > 10000 || count < 1) return 2;
  Grid grid(width, height, resolution, x, y);
  for (int i=0; i<width*height; ++i) {
    int cost;
    std::cin >> cost;
    grid.getCharMap()[i] = cost;
  }
  Plan path;
  for (int i=0; i<n; ++i) path.push_back(read_pose());
  controller.setPlan(path);
  std::cout << std::setprecision(16);
  Pose state;
  Twist previous;
  for (int i=0; i<count; ++i) {
    auto pose = read_pose();
    Twist velocity, cmd;
    std::cin >> velocity.linear.x >> velocity.linear.y >> velocity.angular.z;
    if (dt && i) {
      pose = state;
      velocity = previous;
    }
    std::optional<int64_t> now;
    if (timed) {
      int64_t stamp;
      std::cin >> stamp;
      if (stamp < 0) return 2;
      now = stamp;
    }
    Plan result;
    std::string error;
    const bool ok = controller.compute(pose, velocity, grid, cmd, result, error, true, now);
    if (timed && ok && !controller.reached())
      std::cerr << "preferred " << controller.preferredTurn() << ' ' << controller.detectedOscillation() << '\n';
    if (dt && ok && controller.reached()) return 0;
    if (!ok || result.size()<2) {
      std::cerr << "sample " << i << ": " << error << std::endl;
      return 1;
    }
    // Optional ideal differential drive with zero actuator delay.
    if (dt) {
      state = pose;
      previous = cmd;
      auto& q = state.pose.orientation;
      double yaw = std::atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z));
      const double half = .5*dt*cmd.angular.z;
      const double ds = cmd.linear.x*dt*(half == 0 ? 1. : std::sin(half)/half);
      state.pose.position.x += ds*std::cos(yaw+half);
      state.pose.position.y += ds*std::sin(yaw+half);
      q.x = q.y = 0;
      q.z = std::sin(.5*yaw+half);
      q.w = std::cos(.5*yaw+half);
    }
    std::cout << cmd.linear.x << ' ' << cmd.angular.z;
    for (const auto& p : result) std::cout << ' ' << p.pose.position.x << ' ' << p.pose.position.y;
    std::cout << '\n';
  }
  if (dt) { std::cerr << "Goal not reached within sample budget\n"; return 1; }
}
