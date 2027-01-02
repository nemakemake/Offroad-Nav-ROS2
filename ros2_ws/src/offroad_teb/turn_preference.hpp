#pragma once
#include <cstdint>

namespace offroad {
// ROS 1 TebLocalPlannerROS::configureBackupModes, including the inactive
// branch that becomes reachable when FailureDetector supplies the decision.
struct TurnPreference {
  enum class Direction { none, left, right };
  Direction selected = Direction::none;
  int64_t last_ns = 0;

  // Return true when the previous best planner should receive the selection.
  bool update(bool oscillating, int64_t now, int64_t duration, double measured_omega) {
    const bool recent = now - last_ns < duration;
    if (oscillating) {
      if (!recent) selected = measured_omega > 0 ? Direction::left : Direction::right;
      last_ns = now;
      return true;
    }
    if (!recent && selected != Direction::none) {
      selected = Direction::none;
      return true;
    }
    return false;
  }
};
}
