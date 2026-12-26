#!/usr/bin/env python3
"""Barakuda Waypoint.action over Jazzy Move Base Flex."""
import math
from pathlib import Path
import time

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from mbf_msgs.action import MoveBase
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.time import Time
import tf2_geometry_msgs  # register PoseStamped
from tf2_ros import Buffer, TransformException, TransformListener
from waypoint_manager.action import Waypoint
import yaml


class Manager(Node):
    def __init__(self):
        super().__init__('waypoint')
        config = Path(get_package_share_directory('waypoint_manager')) / 'waypoint_manager.yml'
        for name, value in yaml.safe_load(config.read_text()).items():
            self.declare_parameter(name, value)
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.client = ActionClient(self, MoveBase, '/mbf_simple_server/move_base')
        self.busy = False
        self.server = ActionServer(
            self, Waypoint, 'waypoint', self.execute, callback_group=ReentrantCallbackGroup(),
            goal_callback=self.accept, cancel_callback=lambda _: CancelResponse.ACCEPT)

    def accept(self, request):
        if self.busy or not 1 <= len(request.path.poses) <= 256:
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    async def pause(self):
        future = self.executor.create_future()
        def wake():
            if not future.done():
                future.set_result(None)
        timer = self.create_timer(.05, wake, clock=self.steady)
        try:
            await future
        finally:
            self.destroy_timer(timer)

    async def execute(self, handle):
        child = None
        try:
            path = handle.request.path
            tolerance = self.get_parameter('distance_tolerance').value
            frame = self.get_parameter('path_frame_id').value
            base = self.get_parameter('base_frame_id').value
            deadline = time.monotonic() + 30
            while not (self.client.server_is_ready() and self.tf.can_transform(frame, base, Time())):
                if handle.is_cancel_requested or time.monotonic() > deadline:
                    raise RuntimeError('Canceled or waiting for MBF/TF timed out')
                await self.pause()
            for index, pose in enumerate(path.poses):
                if handle.is_cancel_requested:
                    break
                pose.header.frame_id = pose.header.frame_id or path.header.frame_id or frame
                pose.header.stamp = Time().to_msg()
                target = self.tf.transform(pose, 'odom') if pose.header.frame_id != 'odom' else pose
                target.header.stamp = self.get_clock().now().to_msg()
                child = await self.client.send_goal_async(MoveBase.Goal(target_pose=target))
                if not child.accepted:
                    child = None
                    raise RuntimeError('MoveBase rejected waypoint')
                result = child.get_result_async()
                precise = tolerance <= 0 or index == len(path.poses) - 1
                check_at = 0
                while not result.done() and not handle.is_cancel_requested:
                    now = self.get_clock().now().nanoseconds
                    if not precise and now >= check_at:
                        check_at = now + 500_000_000
                        pos = self.tf.lookup_transform('odom', base, Time()).transform.translation
                        p = target.pose.position
                        if math.hypot(pos.x - p.x, pos.y - p.y) < tolerance:
                            await child.cancel_goal_async()
                            reply = await result
                            if reply.status not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_SUCCEEDED):
                                raise RuntimeError('Intermediate goal failed')
                            child = None
                            break
                    await self.pause()
                if handle.is_cancel_requested:
                    break
                if child is not None:
                    reply = result.result()
                    child = None
                    if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.outcome != 0:
                        raise RuntimeError(reply.result.message)
                handle.publish_feedback(Waypoint.Feedback(current_wp=index))
            if not handle.is_cancel_requested:
                handle.succeed()
                return Waypoint.Result(result=True)
        except (RuntimeError, TransformException) as exc:
            self.get_logger().warning(str(exc))
        finally:
            if child is not None:
                await child.cancel_goal_async()
                await result
            self.busy = False
        if handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        return Waypoint.Result(result=False)


if __name__ == '__main__':
    rclpy.init()
    node = Manager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
