#!/usr/bin/env python3
from pathlib import Path
from time import perf_counter_ns
import os
from array import array
from ament_index_python.packages import get_package_share_directory
from collections import deque

import numpy as np
from offroad_cloth import raster
import yaml
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.msg import Costmap
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_action_status_default, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener


def transform_points(points, transform):
    q = transform.rotation
    xyz = np.array([q.x, q.y, q.z])
    twice_cross = 2 * np.cross(xyz, points)
    t = transform.translation
    return points + q.w * twice_cross + np.cross(xyz, twice_cross) + [t.x, t.y, t.z]


class ElevationMap:
    """Fuse the lowest return per cell, retaining vertical obstacles separately."""

    def __init__(self, size, resolution, step, memory=8., slope=35.):
        self.size = size
        self.resolution = resolution
        self.step = step
        self.memory = memory
        self.max_rise = min(step, resolution * np.tan(np.deg2rad(slope)))
        shape = (size, size)
        self.height = np.zeros(shape, dtype=np.float32)
        self.variance = np.zeros(shape, dtype=np.float32)
        self.seen = np.full(shape, -np.inf)
        self.blocked = np.zeros(shape, dtype=bool)
        self.last_obstacle = np.full(shape, -np.inf)

    def update(self, points, stamp, sensor, *, height_only=False):
        px, py, pz = points.T
        x = np.floor(px / self.resolution + self.size / 2)
        y = np.floor(py / self.resolution + self.size / 2)
        valid = (x >= 0) & (y >= 0) & (x < self.size) & (y < self.size) & np.isfinite(pz)
        x, y = x[valid].astype(int), y[valid].astype(int)
        z = pz[valid]
        low = raster(self.size, self.size, y, x, z, False)
        if not height_only:
            high = raster(self.size, self.size, y, x, z, True)
        rows, cols = np.nonzero(np.isfinite(low))
        idx = (rows, cols)
        measurement = low[idx]
        age = stamp - self.seen[idx]
        residual = measurement - self.height[idx]
        # Range-dependent measurement variance and process noise in m².
        dx = (cols + .5 - self.size / 2) * self.resolution - sensor[0]
        dy = (rows + .5 - self.size / 2) * self.resolution - sensor[1]
        noise = .0004 + .000025 * (dx**2 + dy**2 + (measurement - sensor[2])**2)
        prior = self.variance[idx] + .0005 * np.clip(age, 0, self.memory)
        fresh = (age >= 0) & (age <= self.memory)
        jump = fresh & (np.abs(residual) >= self.step)
        gain = np.where(fresh & ~jump, prior / (prior + noise), 1.)
        self.height[idx] += gain * residual
        self.variance[idx] = gain * noise
        self.seen[idx] = stamp
        if height_only:
            return
        obstacle = (high[idx] - measurement >= self.step) | jump
        # Only a new observation can clear a hazard. Occlusion cannot clear it.
        self.last_obstacle[rows[obstacle], cols[obstacle]] = stamp
        self.blocked[idx] = (stamp - self.last_obstacle[idx]) < min(1., self.memory)
        known = self.seen >= stamp - self.memory
        grid = np.where(known, 0, -1).astype(np.int8)
        grid[known & self.blocked] = 100
        for axis in (0, 1):
            surface = self.height.swapaxes(0, axis)
            mask = known.swapaxes(0, axis)
            out = grid.swapaxes(0, axis)
            edge = mask[1:] & mask[:-1] & (np.abs(np.diff(surface, axis=0)) >= self.max_rise)
            out[1:][edge] = 100
            out[:-1][edge] = 100
        return grid, bool((grid[idx] == 0).any())

    def mark_footprint(self, grid, pose):
        """Seed unknown cells under the robot without erasing measured obstacles."""
        q = pose.rotation
        yaw = np.arctan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        c, s = np.cos(yaw), np.sin(yaw)
        centers = (np.arange(self.size) + .5 - self.size / 2) * self.resolution
        dx = centers - pose.translation.x
        dy = centers - pose.translation.y
        cols = np.flatnonzero(np.abs(dx) <= 1.13)
        rows = np.flatnonzero(np.abs(dy) <= 1.13)
        x, y = np.meshgrid(dx[cols], dy[rows])
        inside = (np.abs(c*x + s*y) <= .95) & (np.abs(c*y - s*x) <= .60)
        i, j = np.nonzero(inside)
        idx = (rows[i], cols[j])
        grid[idx] = np.maximum(grid[idx], 0)

    def cloud(self, header, grid):
        rows, cols = np.nonzero(grid >= 0)
        samples = np.column_stack(((cols + .5 - self.size / 2) * self.resolution,
                                (rows + .5 - self.size / 2) * self.resolution,
                                self.height[rows, cols], self.variance[rows, cols],
                                grid[rows, cols]))
        fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                  for i, name in enumerate(('x', 'y', 'z', 'variance', 'cost'))]
        return point_cloud2.create_cloud(header, fields, samples.astype(np.float32))


class VelocityLimits:
    """Single-layer, non-holonomic lidarsimtuned variant of saturateVelocity."""

    def __init__(self, path):
        params = yaml.safe_load(path.read_text())['TebLocalPlannerROS']
        if (len(params['layers_max_vel']) != 1 or params['max_vel_y'] != 0
                or params.get('use_proportional_saturation', False)
                or params['cmd_angle_instead_rotvel']):
            raise ValueError('Expected the single-layer Barakuda differential-drive profile')
        forward = min(params['layers_max_vel'][0], params['max_vel_x'])
        translation = params.get('max_vel_trans') or forward
        self.forward = min(forward, translation)
        self.reverse = min(params['max_vel_x_backwards'], translation)
        self.angular = params['max_vel_theta']

    def apply(self, command):
        result = Twist()
        if np.isfinite(command.linear.x) and np.isfinite(command.angular.z):
            result.linear.x = max(-self.reverse, min(command.linear.x, self.forward))
            result.angular.z = max(-self.angular, min(command.angular.z, self.angular))
        return result


class Terrain(Node):
    def __init__(self):
        super().__init__('terrain')
        self.step = self.declare_parameter('step_height', 0.22).value
        if not np.isfinite(self.step) or self.step <= 0:
            raise ValueError('step_height must be positive')
        self.memory = self.declare_parameter('memory_seconds', 8.).value
        self.slope = self.declare_parameter('max_slope_deg', 35.).value
        if not np.isfinite(self.memory) or self.memory <= 0 or not 0 < self.slope < 90:
            raise ValueError('Invalid map memory or slope')
        self.surface = ElevationMap(668, .15, self.step, self.memory, self.slope)
        scene = self.declare_parameter('scene', 'baseline').value
        config = Path(get_package_share_directory('offroad_lidar')) / 'config'
        backend = self.declare_parameter('backend', 'nav2').value
        inflation = self.declare_parameter('mbf_inflation', 'costmap').value
        iterations = self.declare_parameter('csf_iterations', 0).value
        adaptive = self.declare_parameter('csf_adaptive', False).value
        passes = self.declare_parameter('mbf_local_passes', 0).value
        if passes and (backend != 'mbf' or scene == 'baseline'):
            raise ValueError('Local CSF inflation requires MBF and a CSF scene')
        fill_gaps = self.declare_parameter('csf_fill_gaps', False).value
        if scene == 'baseline' and (iterations or fill_gaps or adaptive):
            raise ValueError('baseline does not use CSF')
        mode = self.declare_parameter('map_mode', 'rolling').value
        clear_boundary = self.declare_parameter('csf_clear_boundary', False).value
        confirmations = self.declare_parameter('clear_observations', 1).value
        load_path = self.declare_parameter('load_map', '').value
        save_path = self.declare_parameter('save_map', '').value
        self.accumulated = mode == 'accumulated'
        if mode not in ('rolling', 'accumulated') or (self.accumulated and
                (backend != 'mbf' or scene == 'baseline')):
            raise ValueError('Accumulation requires MBF with a CSF scene')
        if not self.accumulated and (load_path or save_path or clear_boundary or confirmations != 1):
            raise ValueError('Select map_mode:=accumulated for persistence or confirmation')
        self.cloth = None
        gpu = self.declare_parameter('gpu_mapping', False).value
        if gpu and (backend != 'mbf' or scene != 'easy' or self.accumulated or adaptive
                    or iterations or passes or fill_gaps):
            raise ValueError('GPU mapping requires easy MBF rolling with original parameters')
        if scene != 'baseline' and not gpu:
            from csf import ClothMap
            if scene not in ('easy', 'medium', 'hard'):
                raise ValueError(f'Unsupported scene: {scene}')
            thresholds = (self.declare_parameter('free_space_threshold', .15).value,
                          self.declare_parameter('inscribed_inflation_obstacle_threshold', .29).value,
                          self.declare_parameter('lethal_obstacle_threshold', .30).value)
            seed = self.declare_parameter('csf_inflation_threshold', .31).value
            gap_iterations = self.declare_parameter('csf_gap_iterations', 0).value
            unknown = self.declare_parameter('inflate_unknown', False).value
            batch = self.declare_parameter('csf_batch_sparse', False).value
            self.cloth = ClothMap(config / f'emc_plugin_config_{scene}.yaml',
                                  self.surface.size, self.surface.resolution, iterations=iterations, adaptive=adaptive,
                                  local_passes=passes, fill_gaps=fill_gaps,
                                  thresholds=thresholds, inflation_threshold=seed, batch_sparse=batch,
                                  inflate_unknown=unknown, gap_iterations=gap_iterations)
            if backend == 'mbf':
                self.cloth.enable_window(config / 'emc_core_param.yaml')
            if backend == 'mbf' and inflation == 'costmap':
                self.cloth.use_global_radius(config / 'costmap_global.yaml')
        if self.accumulated:
            self.cloth.accumulate(confirmations, scene, clear_boundary=clear_boundary)
            if load_path:
                self.cloth.history.load(load_path, self.surface)
                self.cloth.history.restore(self.cloth.center, self.cloth.memory)
            if save_path:
                from std_srvs.srv import Trigger

                def save(request, response):
                    try:
                        self.cloth.history.save(save_path, self.surface)
                        response.success = True
                        response.message = save_path
                    except OSError as exc:
                        response.message = str(exc)
                    return response

                self.create_service(Trigger, 'save_terrain', save)
        self.elevation = self.create_publisher(PointCloud2, 'elevation', 1)
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.last_clock = self.get_clock().now()
        self.last_scan = None
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.navigation = self.declare_parameter('navigation', True).value
        self.publisher = self.create_publisher(OccupancyGrid, 'terrain_map', qos)
        self.local_publisher = (self.create_publisher(OccupancyGrid, 'terrain_local', qos)
                                if backend == 'nav2' else None)
        self.costmaps = [self.create_publisher(Costmap, f'mbf_{layer}_costmap', qos)
                         for layer in ('global', 'local')]
        self.latest_tf = self.declare_parameter("latest_tf", False).value
        self.pending = deque(maxlen=10)
        self.trace_latency = os.environ.get('OFFROAD_TRACE_LATENCY') == '1'
        self.last_map = None
        if self.navigation:
            self.limits = VelocityLimits(config / 'teb_default.yaml')
            self.velocity = self.create_publisher(Twist, 'cmd_vel', 1)
            self.command_enabled = backend != 'mbf'
            if backend == 'mbf':
                self.create_subscription(GoalStatusArray, 'mbf_simple_server/exe_path/_action/status',
                                         self.execution_status, qos_profile_action_status_default)
                self.create_subscription(TwistStamped, 'mbf_simple_server/cmd_vel',
                                         lambda msg: self.forward(msg.twist), 1)
            else:
                self.create_subscription(Twist, 'nav_cmd_vel', self.forward, 1)
        self.create_timer(0.1, self.check_map, clock=self.steady)
        if gpu:
            self.gpu_pair = {}
            for name in ('global', 'local'):
                self.create_subscription(Costmap, f'gpu_{name}_costmap',
                                         self.gpu_callback(name), 1)
            return
        self.create_subscription(PointCloud2, 'ouster/points', self.receive, qos_profile_sensor_data)
        self.create_timer(0.03, self.process)

    def gpu_callback(self, name):
        def receive(msg):
            m = msg.metadata
            stamp = Time.from_msg(m.update_time)
            size = 668 if name == 'global' else 200
            if (msg.header.frame_id != 'odom' or msg.header.stamp != m.update_time
                    or stamp.nanoseconds <= 0 or m.size_x != size or m.size_y != size
                    or len(msg.data) != size*size or abs(m.resolution - .15) > 1e-6
                    or not 0 <= (self.get_clock().now()-stamp).nanoseconds < 450_000_000
                    or (self.last_map is not None and stamp <= self.last_map)):
                return
            self.gpu_pair[name] = msg
            if len(self.gpu_pair) == 2 and all(
                    v.header.stamp == msg.header.stamp for v in self.gpu_pair.values()):
                for pub, key in zip(self.costmaps, ('global', 'local')):
                    pub.publish(self.gpu_pair[key])
                self.gpu_pair.clear()
                self.last_map = stamp
                self.last_update = self.steady.now()
        return receive

    def check_map(self):
        now = self.get_clock().now()
        if now < self.last_clock:
            self.surface = ElevationMap(668, .15, self.step, self.memory, self.slope)
            if self.cloth is not None:
                self.cloth.reset()
            self.last_scan = None
            self.pending.clear()
            if hasattr(self, 'gpu_pair'):
                self.gpu_pair.clear()
            self.last_map = None
            if self.navigation:
                self.velocity.publish(Twist())
        self.last_clock = now
        if self.navigation and self.last_map is not None:
            age = (self.get_clock().now() - self.last_map).nanoseconds
            elapsed = (self.steady.now() - self.last_update).nanoseconds
            if age < 0 or max(age, elapsed) > 1_000_000_000:
                self.last_map = None
                self.velocity.publish(Twist())

    def execution_status(self, msg):
        # MBF 1.2.1 can terminate with ROBOT_STUCK after publishing a nonzero
        # command. Also reject late TwistStamped samples after the action ends.
        active = any(entry.status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING)
                     for entry in msg.status_list)
        if self.command_enabled and not active:
            self.velocity.publish(Twist())
        self.command_enabled = active

    def forward(self, cmd):
        self.check_map()
        enabled = self.command_enabled and self.last_map is not None
        self.velocity.publish(self.limits.apply(cmd) if enabled else Twist())

    def scan_event(self, event, cloud=None):
        if self.trace_latency:
            stamp = Time.from_msg(cloud.header.stamp).nanoseconds if cloud is not None else -1
            self.get_logger().info(
                f'scan_trace event={event} stamp_ns={stamp} ros_ns={self.get_clock().now().nanoseconds} '
                f'steady_ns={perf_counter_ns()} pending={len(self.pending)}')

    def receive(self, cloud):
        received = perf_counter_ns()
        if len(self.pending) == self.pending.maxlen:
            self.scan_event('overflow', self.pending[0][0])
        self.pending.append((cloud, received))
        self.scan_event('received', cloud)

    def next_scan(self):
        # Wait for the matching TF without losing every scan to a delayed TF stream.
        now = self.get_clock().now()
        # Keep a spare scan for delayed TF, but avoid processing a one-second backlog.
        while not self.latest_tf and len(self.pending) > 2:
            self.scan_event('backlog', self.pending[0][0])
            self.pending.popleft()
        # Pop from the right in descending stamp order. Retain newer scans
        # waiting for clock or TF, even when DDS delivers out of order.
        if self.latest_tf:
            self.pending = deque(sorted(self.pending, key=lambda pair:
                Time.from_msg(pair[0].header.stamp).nanoseconds), maxlen=self.pending.maxlen)
        for index in range(len(self.pending) - 1, -1, -1):
            pos = index if self.latest_tf else 0
            cloud, received = self.pending[pos]
            stamp = Time.from_msg(cloud.header.stamp)
            age = now - stamp
            if (self.last_scan is not None and stamp <= self.last_scan) or age > Duration(seconds=1):
                self.scan_event('expired' if age > Duration(seconds=1) else 'duplicate', cloud)
                del self.pending[pos]
                continue
            if stamp > now:
                if stamp - now > Duration(seconds=1):
                    self.scan_event('future_drop', cloud)
                    del self.pending[pos]
                    continue
                self.scan_event('wait_clock', cloud)
                if self.latest_tf:
                    continue
                return None
            try:
                tf = self.buffer.lookup_transform('odom', cloud.header.frame_id, stamp)
                base = self.buffer.lookup_transform('odom', 'base_link', stamp)
            except TransformException as exc:
                self.get_logger().warning(str(exc), throttle_duration_sec=5)
                if age > Duration(seconds=.25):
                    self.scan_event('tf_drop', cloud)
                    del self.pending[pos]
                    continue
                self.scan_event('wait_tf', cloud)
                if self.latest_tf:
                    continue
                return None
            self.scan_event('ready', cloud)
            del self.pending[pos]
            for _ in range(pos):
                self.scan_event('superseded', self.pending.popleft()[0])
            return cloud, stamp, tf, base, received
        return None

    def process(self):
        self.check_map()
        scan = self.next_scan()
        if scan is None:
            return
        cloud, stamp, tf, base, received = scan
        ready = perf_counter_ns()
        try:
            raw = point_cloud2.read_points(cloud, field_names=['x', 'y', 'z'])
        except (AssertionError, ValueError, TypeError, KeyError, IndexError) as exc:
            self.get_logger().warning(f'Invalid point cloud: {exc}', throttle_duration_sec=5)
            return
        self.last_scan = stamp
        points = np.column_stack([raw[name] for name in ('x', 'y', 'z')])
        msg = OccupancyGrid()
        msg.header.frame_id = 'odom'
        msg.header.stamp = cloud.header.stamp
        msg.info.width = msg.info.height = self.surface.size
        msg.info.resolution = self.surface.resolution
        msg.info.origin.position.x = msg.info.origin.position.y = -self.surface.size * self.surface.resolution / 2
        msg.info.origin.orientation.w = 1.0
        t = tf.transform.translation
        xyz = transform_points(points, tf.transform)
        diagnostics = self.elevation.get_subscription_count() > 0
        mapped = perf_counter_ns()
        valid = None
        if self.accumulated:
            valid = self.cloth.valid_returns(points)
            self.surface.update(xyz[valid], stamp.nanoseconds * 1e-9, (t.x, t.y, t.z), height_only=True)
        elif self.cloth is None or diagnostics:
            grid, usable = self.surface.update(xyz, stamp.nanoseconds * 1e-9, (t.x, t.y, t.z))
        if self.cloth is not None:
            position = base.transform.translation
            origin = np.array([position.x, position.y, position.z])
            grid, usable = self.cloth.update(xyz, points, origin, stamp.nanoseconds, valid_raw=valid)
            if self.trace_latency and self.cloth.stop is not None:
                stop = self.cloth.stop
                self.get_logger().info(
                    f'csf_trace stamp_ns={stamp.nanoseconds} steps={stop.steps} reason={stop.reason}')
        if self.local_publisher is not None and self.local_publisher.get_subscription_count():
            local = grid.copy() if self.cloth is None else self.cloth.local_grid()
            if usable:
                self.surface.mark_footprint(local, base.transform)
            msg.data = array('b', local.tobytes())
            self.local_publisher.publish(msg)
        computed = perf_counter_ns()
        if any(pub.get_subscription_count() for pub in self.costmaps):
            if self.cloth is None:
                costs = np.where(grid < 0, 255, np.where(grid == 100, 254, 0)).astype(np.uint8)
                layers = (costs, costs)
            else:
                layers = self.cloth.mbf_layers(self.cloth.inflated)
            cm = Costmap()
            cm.header = msg.header
            cm.metadata.update_time = msg.header.stamp
            cm.metadata.resolution = msg.info.resolution
            cm.metadata.size_x = cm.metadata.size_y = self.surface.size
            cm.metadata.origin = msg.info.origin
            for pub, values in zip(self.costmaps, layers):
                if pub is self.costmaps[1] and hasattr(self.cloth, 'center'):
                    from copy import deepcopy
                    cm.metadata.origin = deepcopy(msg.info.origin)
                    cm.metadata.size_x = cm.metadata.size_y = self.cloth.size
                    x, y = (self.cloth.center - self.cloth.size / 2) * self.cloth.resolution
                    cm.metadata.origin.position.x = float(x)
                    cm.metadata.origin.position.y = float(y)
                cm.data = array('B', values.tobytes())
                pub.publish(cm)
            if self.trace_latency:
                sent = perf_counter_ns()
                self.get_logger().info(
                    f'map_trace stamp_ns={stamp.nanoseconds} queue_tf_ns={ready-received} '
                    f'decode_transform_ns={mapped-ready} mapping_ns={computed-mapped} '
                    f'costmaps_ns={sent-computed} total_ns={sent-received}')
        if diagnostics:
            self.elevation.publish(self.surface.cloud(msg.header, grid))
        if usable:
            self.surface.mark_footprint(grid, base.transform)
        msg.data = array('b', grid.tobytes())
        self.publisher.publish(msg)
        if usable:
            self.last_update = self.steady.now()
            self.last_map = stamp


if __name__ == '__main__':
    rclpy.init()
    node = Terrain()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
