from pathlib import Path
import numpy as np
import rosbag2_py as bag
from rclpy.serialization import serialize_message
from rclpy.time import Time
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Header
from analyze_bag import CLOUD, TOPICS
from replay_csf import SIZE, connected, observations, run


def return_bag(path):
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(path), storage_id='mcap'), bag.ConverterOptions('', ''))
    for i, name in enumerate(('/tf', '/tf_static', CLOUD)):
        writer.create_topic(bag.TopicMetadata(id=i+1, name=name, type=TOPICS[name], serialization_format='cdr'))
    x, y = np.meshgrid(np.arange(-3, 3, .1), np.arange(-3, 3, .1))
    cloud = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.5))).astype('f')
    for i, pos in enumerate((0., 33., 0.)):
        stamp = (i+1)*10**9
        header = Header(stamp=Time(nanoseconds=stamp).to_msg(), frame_id='odom')
        tr = TransformStamped(header=header, child_frame_id='base_link')
        tr.transform.rotation.w = 1.
        tr.transform.translation.x = pos
        writer.write('/tf', serialize_message(TFMessage(transforms=[tr])), stamp)
        if i == 0:
            fixed = TransformStamped(child_frame_id='os_sensor')
            fixed.header.frame_id = 'base_link'
            fixed.transform.rotation.w = 1.
            writer.write('/tf_static', serialize_message(TFMessage(transforms=[fixed])), stamp)
        header.frame_id = 'os_sensor'
        points = cloud if i != 2 else cloud[cloud[:, 0] > 0]
        writer.write(CLOUD, serialize_message(create_cloud_xyz32(header, points)), stamp)
    writer.close()


def test_return(tmp_path):
    path = tmp_path / 'return'
    return_bag(path)
    rows = run(observations(path, {}), tmp_path / 'results', 'easy', 3,
               (2., 0.), (-5., -5., 38., 5.), np.full((SIZE, SIZE), -.5))
    assert len(rows) == 6
    assert rows[-1]['known'] == rows[3]['known'] == 2*rows[0]['known']
    assert rows[-2]['known'] < rows[0]['known']
    assert rows[-1]['rmse_m'] == 0
    assert rows[-1]['connected_after']


def test_barrier():
    grid = np.zeros((SIZE, SIZE), dtype=np.uint8)
    grid[:, 350] = 254
    assert not connected(grid, (0, 0), 0, (5, 0))
    grid[330, 350] = 255
    assert connected(grid, (0, 0), 0, (5, 0))
    assert connected(grid, (0, 0), 0, (80, 0)) is None


if __name__ == '__main__':
    import sys
    return_bag(Path(sys.argv[1]))


def test_metrics(tmp_path):
    from run_metrics import Run
    from nav_msgs.msg import Path as Route, Odometry
    from nav2_msgs.msg import Costmap
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Bool
    from rosgraph_msgs.msg import Clock
    from array import array
    run = Run(tmp_path, [4., 0.], .1, [2., 0., .3])
    grid = Costmap()
    grid.header.frame_id = 'odom'
    grid.metadata.resolution = 1.
    grid.metadata.origin.orientation.w = 1.
    grid.metadata.size_x, grid.metadata.size_y = 5, 1
    grid.data = array('B', [0]*5)
    route = Route()
    route.header.frame_id = 'odom'
    route.poses = [PoseStamped() for _ in range(3)]
    route.poses[1].pose.position.x = 2.
    route.poses[2].pose.position.x = 4.
    odom = Odometry()
    odom.header.frame_id = 'odom'
    for i in range(5):
        stamp = Time(seconds=i).to_msg()
        run.feed('/clock', Clock(clock=stamp))
        odom.pose.pose.position.x = float([0,1,1,1,4][i])
        odom.twist.twist.linear.x = float([1,0,0,0,1][i])
        run.feed('/imu/odometry', odom)
        run.feed('/collision', Bool(data=i in (2,3)))
        grid.metadata.update_time = stamp
        if i == 1:
            grid.data[2] = 254
        run.feed('/mbf_global_costmap', grid)
        if i == 3:
            route.poses[1].pose.position.y = 2.
        run.feed('/plan', route)
    r = run.finish()
    assert r['replan_s'] == 2 and r['map_updates']['hz'] == 1
    assert r['contacts'] == r['pauses'] == 1
    assert r['distance_m'] == r['arrival_s'] == 4
    assert len(list(tmp_path.glob('*.npz'))) == 4


def test_sensor_range_and_goal_index():
    from replay_csf import cell, make_map
    assert cell((2.51, .01)) == (334, 350)
    points = np.array([[0, 0, 0], [.499, 0, 0], [0, -.5, 0], [.4, .4, 0], [np.nan, 1, 0]])
    for count in (0, 1):
        assert make_map('easy', count).valid_returns(points).tolist() == [False, False, True, True, False]


def test_adaptive_return(tmp_path):
    path = tmp_path / 'adaptive'
    return_bag(path)
    rows = run(observations(path, {}), tmp_path/'output', 'easy', 1,
               adaptive=True, iterations=240)
    assert len(rows) == 6
    assert all(140 <= row['csf_steps'] <= 240 for row in rows)
    assert all(row['csf_reason'] in ('stable', 'limit') for row in rows)
