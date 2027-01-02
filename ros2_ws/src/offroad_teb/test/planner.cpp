#include "../controller.hpp"
#include "../turn_preference.hpp"
#include <teb_local_planner/recovery_behaviors.h>
#include <gtest/gtest.h>
#include <global_planner/astar.h>
#include <global_planner/grid_path.h>
#include <global_planner/quadratic_calculator.h>

namespace {
constexpr int n = 15;
struct Planner : testing::Test {
  global_planner::QuadraticCalculator calculator{n,n};
  global_planner::AStarExpansion search{&calculator,n,n};
  global_planner::GridPath trace{&calculator};
  unsigned char costs[n*n]{};
  float potential[n*n];
  std::vector<std::pair<float,float>> path;

  Planner() {
    search.setLethalCost(254);
    trace.setSize(n,n);
    for (int i = 0; i < n; ++i) {
      costs[i] = costs[n*(n-1)+i] = costs[i*n] = costs[i*n+n-1] = 254;
      costs[i*n+7] = 254;
    }
  }

  bool plan() {
    return search.calculatePotentials(costs, 2, 7, 12, 7, 2*n*n, potential);
  }
};

TEST_F(Planner, ClosedWall) {
  EXPECT_FALSE(plan());
}

TEST_F(Planner, UnknownGap) {
  costs[4*n+7] = 255;
  search.setHasUnknown(false);
  EXPECT_FALSE(plan());
  search.setHasUnknown(true);
  ASSERT_TRUE(plan());
  ASSERT_TRUE(trace.getPath(potential, 2, 7, 12, 7, path));
  ASSERT_GT(path.size(), 2u);
  EXPECT_EQ(path.front(), std::make_pair(12.f,7.f));
  EXPECT_EQ(path.back(), std::make_pair(2.f,7.f));
  for (auto [x,y] : path) EXPECT_NE(costs[int(y)*n+int(x)], 254);
}

TEST_F(Planner, EndpointNearBorder) {
  ASSERT_TRUE(search.calculatePotentials(costs, 2, 7, 1, 1, 2*n*n, potential));
  search.clearEndpoint(costs, potential, 1, 1, 2);
  EXPECT_TRUE(trace.getPath(potential, 2, 7, 1, 1, path));
}
}

// q123 cell centres on an empty local grid. Mirror the bend to catch a
// direction-specific tuning. This checks TEB, not simulated wheel dynamics.
TEST(Turn, TracksBothDirections) {
  for (int sign : {-1, 1}) {
    offroad::Controller ctrl;
    EXPECT_DOUBLE_EQ(ctrl.parameter("weight_viapoint"), 1.);
    ctrl.configure("weight_viapoint", 5.);
    offroad::Grid grid(200, 200, .15, -15., -15., 0);
    offroad::Plan path;
    for (int i = -1; i <= 35; ++i) {
      offroad::Pose p;
      p.pose.position.x = (i + .5)*.15;
      p.pose.position.y = sign*((i == 35 ? 18 : std::clamp(i-2, -1, 17)) + .5)*.15;
      p.pose.orientation.w = 1.;
      path.push_back(p);
    }
    path.push_back(path.back());
    ASSERT_TRUE(ctrl.setPlan(path));
    offroad::Pose robot;
    robot.pose.position.x = -.03162;
    robot.pose.position.y = sign*(-.00147);
    robot.pose.orientation.w = 1.;
    offroad::Twist v;
    double yaw = 0;
    constexpr double dt = .0625;
    for (int k = 0; k < 186; ++k) {
      auto& p = robot.pose.position;
      double error = 100;
      for (size_t j = 1; j < path.size(); ++j) {
        auto a = path[j-1].pose.position, b = path[j].pose.position;
        double dx = b.x-a.x, dy = b.y-a.y;
        if (dx == 0 && dy == 0) continue;
        double t = std::clamp(((p.x-a.x)*dx+(p.y-a.y)*dy)/(dx*dx+dy*dy), 0., 1.);
        error = std::min(error, std::hypot(p.x-a.x-t*dx, p.y-a.y-t*dy));
      }
      ASSERT_LE(error, .19);
      offroad::Plan band;
      offroad::Twist cmd;
      std::string reason;
      ASSERT_TRUE(ctrl.compute(robot, v, grid, cmd, band, reason, true)) << reason;
      if (ctrl.reached()) break;
      EXPECT_GE(cmd.linear.x, 0.);
      v = cmd;
      double half = dt*v.angular.z/2;
      double ds = dt*v.linear.x*(half == 0 ? 1. : std::sin(half)/half);
      p.x += ds*std::cos(yaw+half);
      p.y += ds*std::sin(yaw+half);
      yaw += 2*half;
      robot.pose.orientation.z = std::sin(yaw/2);
      robot.pose.orientation.w = std::cos(yaw/2);
    }
    EXPECT_TRUE(ctrl.reached());
  }
}

// ROS 1 includes one point beyond 85% of half the longer map side.
// Orientation comes from the next three segments, not the terminal quaternion.
TEST(Turn, LocalWindowAndHeading) {
  offroad::Controller ctrl;
  ctrl.configure("max_global_plan_lookahead_dist", 5.);
  offroad::Grid grid(162, 150, .05, -1.6, -3.75, 0);
  offroad::Plan path, band;
  for (int i = 0; i <= 44; ++i) {
    offroad::Pose p;
    p.pose.position.x = std::min(i, 35) * .1;
    p.pose.position.y = std::max(i-35, 0) * .1;
    p.pose.orientation.w = 1.;
    path.push_back(p);
  }
  ASSERT_TRUE(ctrl.setPlan(path));
  offroad::Twist command;
  std::string error;
  ASSERT_TRUE(ctrl.compute(path.front(), offroad::Twist(), grid, command, band, error, true)) << error;
  ASSERT_FALSE(band.empty());
  const auto& goal = band.back().pose;
  EXPECT_NEAR(goal.position.x, 3.5, 1e-8);
  EXPECT_NEAR(goal.position.y, 0., 1e-8);
  EXPECT_NEAR(2*std::atan2(goal.orientation.z, goal.orientation.w), std::acos(0.), 1e-8);
}

TEST(Turn, OscillationClockAndPlanLifetime) {
  offroad::Grid grid(200, 200, .15, -15., -15., 0);
  offroad::Plan path(21);
  for (size_t i = 0; i < path.size(); ++i) {
    path[i].pose.orientation.w = 1.;
    path[i].pose.position.x = .15*i;
  }
  offroad::Controller ctrl;
  auto step = [&](int64_t ns, double omega, const char* expected) {
    offroad::Twist v, cmd;
    v.angular.z = omega;
    offroad::Plan band;
    std::string error;
    ASSERT_TRUE(ctrl.compute(path.front(), v, grid, cmd, band, error, true, ns)) << error;
    EXPECT_STREQ(ctrl.preferredTurn(), expected);
    ASSERT_FALSE(band.empty());
    EXPECT_EQ(band.front().header.stamp.sec, 0);
  };
  constexpr int64_t delay = 10000000000LL;
  ASSERT_TRUE(ctrl.setPlan(path));
  step(delay-1, 1e-6, "none");
  step(delay, 1e-6, "none");  // Only 1 ns since previous call.
  step(2*delay, 1e-6, "left");
  ASSERT_TRUE(ctrl.setPlan(path));
  step(2*delay+1, -1e-6, "left");
  step(3*delay, -1e-6, "left");
  step(4*delay, 0., "right");
  ctrl.reset();
  EXPECT_STREQ(ctrl.preferredTurn(), "none");
  ASSERT_TRUE(ctrl.setPlan(path));
  step(delay, -1e-6, "right");
}

TEST(Turn, FailureDetectorWindowAndClear) {
  teb_local_planner::FailureDetector detector;
  detector.setBufferLength(120);
  offroad::Twist command;
  auto feed = [&](double v, double w) {
    command.linear.x = v;
    command.angular.z = w;
    detector.update(command, 5., .5, 1., .1, .1);
    return detector.isOscillating();
  };
  for (int i = 0; i < 59; ++i) EXPECT_FALSE(feed(0., i%2 ? -.4 : .4));
  EXPECT_TRUE(feed(0., -.4));
  detector.clear();
  EXPECT_FALSE(detector.isOscillating());
  for (int i = 0; i < 60; ++i) EXPECT_FALSE(feed(0., i < 30 ? .4 : -.4));
  EXPECT_TRUE(feed(0., .4));  // second crossing
  for (int i = 0; i < 120; ++i) feed(0., 0.);
  EXPECT_FALSE(detector.isOscillating());
  for (double v : {1., -.1}) {
    detector.clear();
    for (int i = 0; i < 120; ++i) EXPECT_FALSE(feed(v, i%2 ? -.4 : .4));
  }
}

TEST(Turn, ExpireAfterLastDetection) {
  offroad::TurnPreference pref;
  using Dir = offroad::TurnPreference::Direction;
  constexpr int64_t delay = 10000000000LL;
  EXPECT_FALSE(pref.update(false, delay, delay, 1.));
  EXPECT_TRUE(pref.update(true, delay, delay, 1.));
  EXPECT_TRUE(pref.update(true, delay+1, delay, -1.));
  EXPECT_EQ(pref.selected, Dir::left);
  EXPECT_FALSE(pref.update(false, 2*delay, delay, -1.));
  EXPECT_EQ(pref.selected, Dir::left);
  EXPECT_TRUE(pref.update(false, 2*delay+1, delay, -1.));
  EXPECT_EQ(pref.selected, Dir::none);
  EXPECT_TRUE(pref.update(true, 3*delay, delay, 0.));
  EXPECT_EQ(pref.selected, Dir::right);
}

TEST(Turn, DetectorDoesNotForcePreferenceOnStart) {
  offroad::Controller ctrl;
  EXPECT_THROW(ctrl.useFailureDetector(0.), std::invalid_argument);
  ctrl.useFailureDetector(12.);
  offroad::Grid grid(200, 200, .15, -15., -15., 0);
  offroad::Plan path(21), band;
  for (size_t i = 0; i < path.size(); ++i) {
    path[i].pose.orientation.w = 1.;
    path[i].pose.position.x = .15*i;
  }
  offroad::Twist v, cmd;
  v.angular.z = 1.e-6;
  std::string error;
  for (int i = 0; i < 2; ++i) {
    ctrl.reset();
    ASSERT_TRUE(ctrl.setPlan(path));
    ASSERT_TRUE(ctrl.compute(path.front(), v, grid, cmd, band, error, true, 10000000000LL)) << error;
    EXPECT_FALSE(ctrl.detectedOscillation());
    EXPECT_STREQ(ctrl.preferredTurn(), "none");
  }
}

// Synthetic alternating headings exercise the real last_cmd -> detector ->
// preference chain. No velocity is published and no route success is inferred.
TEST(Turn, AlternatingHeadingActivatesDetector) {
  offroad::Grid grid(200, 200, .15, -15., -15., 0);
  offroad::Plan path(2), band;
  for (auto& pose : path) pose.pose.orientation.w = 1.;
  path.back().pose.position.x = .15;
  for (double omega : {-.001, .001}) {
    offroad::Controller ctrl;
    ctrl.useFailureDetector(12.);
    ASSERT_TRUE(ctrl.setPlan(path));
    offroad::Twist v, cmd;
    v.angular.z = omega;
    std::string error;
    auto robot = path.front();
    for (int i = 0; i < 60; ++i) {
      robot.pose.orientation.z = std::sin(i%2 ? -.7 : .7);
      robot.pose.orientation.w = std::cos(.7);
      ASSERT_TRUE(ctrl.compute(robot, v, grid, cmd, band, error, true,
                               10000000000LL + i*83333333LL)) << error;
      ASSERT_FALSE(ctrl.reached());
      EXPECT_EQ(ctrl.detectedOscillation(), i == 59);
      EXPECT_STREQ(ctrl.preferredTurn(), i < 59 ? "none" : (omega > 0 ? "left" : "right"));
    }
    ctrl.reset();
    EXPECT_FALSE(ctrl.detectedOscillation());
    EXPECT_STREQ(ctrl.preferredTurn(), "none");
  }
}
