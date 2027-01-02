"""Build a separate offline replay executable. Never modify the installed controller."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

build, dest = (Path(arg).resolve() for arg in sys.argv[1:3])
if dest.exists():
    raise FileExistsError(dest)
if sys.argv[3:] == ['--inputs']:
    controller = Path(__file__).resolve().parents[1]/'ros2_ws/src/offroad_teb/controller.cpp'
    source = '#include <iomanip>\n#include <iostream>\n' + controller.read_text()
    marker = '  state.current_best = true;'
    if source.count(marker) != 1:
        raise ValueError(marker)
    source = source.replace(marker, r'''
      std::cerr << std::setprecision(17) << "INPUT " << state.path.size() << ' '
                << local.size() << ' ' << state.via.size() << ' '
                << cfg.trajectory.dt_ref << ' ' << cfg.trajectory.dt_hysteresis << ' '
                << cfg.trajectory.control_look_ahead_poses;
      for (const auto& p : local)
        std::cerr << ' ' << p.pose.position.x << ' ' << p.pose.position.y << ' '
                  << tf2::getYaw(p.pose.orientation);
      for (const auto& v : state.via) std::cerr << ' ' << v.x() << ' ' << v.y();
      for (int i=0; i<planner.teb().sizeTimeDiffs(); ++i)
        std::cerr << ' ' << planner.teb().TimeDiff(i);
      std::cerr << '\n';
    ''' + marker)
elif not sys.argv[3:]:
    source = (build/'port/src/optimal_planner.cpp').read_text()
    start = source.index('bool TebOptimalPlanner::plan(const std::vector')
    pos = source.index('if (!teb_.isInit())', start)
    source = source[:pos] + 'if (probe("cold")) teb_.clearTimedElasticBand();\n  ' + source[pos:]
    for call, mode in [('AddEdgesTimeOptimal', 'no_time'), ('AddEdgesShortestPath', 'no_length'),
                       ('AddEdgesViaPoints', 'no_via'), ('AddEdgesPreferRotDir', 'no_preference')]:
        key = call + '();'
        if source.count(key) != 1:
            raise ValueError(key)
        source = source.replace(key, f'if (!probe("{mode}")) {key}')
    source = '''#include <cstdlib>
    #include <string>
    static bool probe(const char* mode) {
      const char* value = std::getenv("TEB_GRAPH_PROBE");
      return value && std::string(value) == mode;
    }
    ''' + source
else:
    raise ValueError('Expected BUILD DEST [--inputs]')
cmake = build/'CMakeFiles'
flags = [arg for line in (cmake/'offroad_teb.dir/flags.make').read_text().splitlines()
         if line.startswith('CXX_') for arg in shlex.split(line.split(' = ', 1)[1])]
link = shlex.split((cmake/'turn_replay.dir/link.txt').read_text())
link[link.index('-o')+1] = str(dest)
with tempfile.TemporaryDirectory() as tmp:
    cpp = Path(tmp)/'probe.cpp'
    cpp.write_text(source)
    subprocess.run([link[0], *flags, '-Wl,-E', str(cpp), *link[1:]], cwd=build, check=True)
