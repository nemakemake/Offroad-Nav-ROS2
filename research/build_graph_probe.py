"""Build a separate offline replay executable. Never modify the installed controller."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

build, dest = (Path(arg).resolve() for arg in sys.argv[1:])
source = (build/'port/src/optimal_planner.cpp').read_text()
start = source.index('bool TebOptimalPlanner::plan(const std::vector')
pos = source.index('if (!teb_.isInit())', start)
source = source[:pos] + 'if (probe("cold")) teb_.clearTimedElasticBand();\n  ' + source[pos:]
for call, mode in [('AddEdgesTimeOptimal', 'no_time'), ('AddEdgesShortestPath', 'no_length'),
                   ('AddEdgesViaPoints', 'no_via')]:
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
cmake = build/'CMakeFiles'
flags = [arg for line in (cmake/'offroad_teb.dir/flags.make').read_text().splitlines()
         if line.startswith('CXX_') for arg in shlex.split(line.split(' = ', 1)[1])]
link = shlex.split((cmake/'turn_replay.dir/link.txt').read_text())
link[link.index('-o')+1] = str(dest)
with tempfile.TemporaryDirectory() as tmp:
    cpp = Path(tmp)/'probe.cpp'
    cpp.write_text(source)
    subprocess.run([link[0], *flags, '-Wl,-E', str(cpp), *link[1:]], cwd=build, check=True)
