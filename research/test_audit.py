from pathlib import Path
from types import SimpleNamespace
import pytest
from geometry_msgs.msg import PoseStamped
from audit_inflation import swept
from replay_csf import cell


def test_sweep_between_poses():
    poses = [PoseStamped(), PoseStamped()]
    for p in poses:
        p.pose.orientation.w = 1.
    poses[-1].pose.position.x = 4.
    mask = swept(poses)
    assert mask[cell((2., .6))]
    assert not mask[cell((2., .9))]
    assert not swept([]).any()


@pytest.mark.parametrize('graph,age,gap,last,start,y,x,reason', [
    (True, .449, .16, 8, 0, .19, 1, None),
    (False, 0, 1, 9, 0, 0, 1, 'cmd_vel_graph'),
    (True, .45, 1, 9, 0, 0, 1, 'age_global'),
    (True, -.45, 1, 9, 0, 0, 1, 'age_global'),
    (True, 0, .15, 9, 0, 0, 1, 'clearance'),
    (True, 0, 1, 7, 0, 0, 1, 'no_progress'),
    (True, 0, 1, 9, -11, 0, 1, 'timeout'),
    (True, 0, 1, 9, 0, .2, 1, 'lateral'),
    (True, 0, 1, 9, 0, 0, 2.65, 'longitudinal'),
])
def test_guard_reason(graph, age, gap, last, start, y, x, reason):
    # Exercise only the pure decision function added by our patch, never a ROS client.
    patch = Path(__file__).with_name('monitor_reason.patch').read_text()
    block = patch[patch.index('+def trip('):].split(' def clearance():')[0]
    source = '\n'.join(line[1:] for line in block.splitlines() if line.startswith('+'))
    scope = dict(single=lambda: graph, ages=lambda: {'global': age},
                 time=SimpleNamespace(monotonic=lambda: 10))
    exec(source, scope)
    assert scope['trip'](SimpleNamespace(x=x, y=y), gap, last, start)[0] == reason
