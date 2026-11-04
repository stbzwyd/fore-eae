"""Early H20 E0 adapter: unchanged policy/worker; all writable cache is shared."""
import json
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
SHARED = Path('/data/yandong_claude_xfer/fore_eae')


def main():
    if '--plan' not in sys.argv and socket.gethostname() != 'dsw-256313-7c5577578f-l44qk':
        raise RuntimeError('Early evaluation is H20-4 only')
    job = json.loads(Path(sys.argv[sys.argv.index('--job') + 1]).read_text())
    out = Path(job['out']).resolve()
    out.relative_to(SHARED)
    if job['kind'] != 'e0':
        raise ValueError('This finite early campaign permits E0 only')
    sys.path.insert(0, str(E/'eval'))
    import eae_launch
    # Mature launcher hardcodes /tmp/eae_eval_cache. Redirect its constructor
    # for that one path, before the launcher creates its cache directory.
    # No environment GPU remapping here: launch_eval passes physical indices.
    original_path = eae_launch.Path
    eae_launch.Path = lambda value, *args: (
        out.parent.parent/'cache' if str(value) == '/tmp/eae_eval_cache'
        else original_path(value, *args))
    import launch_eval
    return launch_eval.main()


if __name__ == '__main__':
    main()
