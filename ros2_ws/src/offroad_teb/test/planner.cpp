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
