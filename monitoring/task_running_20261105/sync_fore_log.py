"""Publish readable FORE documents to fore/log without changing experiment inputs."""
import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urlsplit


HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
RUNS = E.parent
LOG = RUNS.parents[1] / 'log'
LIBERO = RUNS / '20261116_pi05_libero_bottleneck'
WRIST = E / 'training/supplement_20261119'
PAPER = E / 'paper/table_draft_20261111'
ASSETS = {'.md', '.tex', '.pdf', '.svg', '.html', '.png', '.csv', '.mmd', '.txt', '.json'}
LINK = re.compile(r'(\]\()(<[^>\n]+>|[^\s()]+)(?=\)|\s+["\'])')


def documents():
    files = {}
    for folder in ('docs', 'reports'):
        for src in (E / folder).rglob('*'):
            if src.suffix.lower() in ASSETS and src.is_file():
                files[src] = LOG / 'archive' / src.relative_to(E)
    for folder in ('validation', 'training', 'eval', 'monitoring'):
        for src in (E / folder).glob('*/*.md'):
            files[src] = LOG / 'archive' / src.relative_to(E)
    for src in PAPER.iterdir():
        if src.suffix.lower() in ASSETS and src.is_file():
            files[src] = LOG / 'paper' / src.name

    primary = (
        'G4_PROGRESS.md', 'RESULTS_LEDGER.md', 'ALL_TASK_RESULTS_20261112.md',
        'PAPER_DRAFT_ZH_20261111.md', 'SEMANTIC_STEP_GATE_20261118.md',
        'STEPCMD_CLOSEDLOOP_RESULTS_20261117.md', 'SELECTED_WORST_BEST_CASES_20261116.md',
    )
    for name in primary:
        files[E / 'docs' / name] = LOG / name
    current = {
        E / 'training/relation_cf_20261124/README.md': 'RELATION_CF_PILOT.md',
        E / 'training/relation_cf_20261124/runtime/PIPELINE.json': 'status/RELATION_CF_PIPELINE.json',
        E / 'training/relation_cf_20261124/runtime/DATA_GATE.json': 'status/RELATION_CF_DATA_GATE.json',
        E / 'training/relation_cf_20261124/evaluation/RESULTS.json': 'status/RELATION_CF_RESULTS.json',
        E / 'validation/adaptive_horizon_judgment_20261124/REPORT.md': 'EXEC25_JUDGMENT.md',
        E / 'task_runing.md': 'task_runing.md',
        E / 'validation/interface_diagnosis_20261117/VIDEO_INDEX.md': 'VIDEO_INDEX.md',
        E / 'validation/semantic_step_gate_20261118/OFFLINE_REPORT.md': 'SEMANTIC_OFFLINE_REPORT.md',
        RUNS / '20261019_pi05_control_confirmation/evaluation/RESULTS.md': 'ROBOTWIN_B0_RESULTS.md',
        LIBERO / 'README.md': 'LIBERO_TRAINING.md',
        LIBERO / 'eval40x10/RESULTS.md': 'LIBERO_RESULTS.md',
        LIBERO / 'eval_plus/RESULTS.md': 'LIBERO_PLUS_RESULTS.md',
        LIBERO / 'eval_plus/STATUS.json': 'status/LIBERO_PLUS_STATUS.json',
        LIBERO / 'eval_plus/REGISTRATION.json': 'status/LIBERO_PLUS_REGISTRATION.json',
        WRIST / 'EVAL_CONTRACT.json': 'status/WRIST_EVAL_CONTRACT.json',
        WRIST / 'runtime/QUEUE_STATUS.json': 'status/WRIST_TRAINING_STATUS.json',
        WRIST / 'evaluation/RESULTS.md': 'WRIST_RESULTS.md',
        WRIST / 'evaluation/tanh_alpha.png': 'tanh_alpha.png',
        WRIST / 'full50_20261120/RESULTS.md': 'WRIST_FULL50_RESULTS.md',
        WRIST / 'full50_20261120/REGISTRATION.json': 'status/WRIST_FULL50_REGISTRATION.json',
    }
    files.update({src: LOG / dest for src, dest in current.items()})
    return files


def update_links(body, src, dest, files):
    def replacement(match):
        target = match[2].strip('<>')
        if target.startswith(('#', '//')) or urlsplit(target).scheme:
            return match[0]
        path, marker, fragment = target.partition('#')
        original = Path(os.path.normpath(src.parent / unquote(path)))
        if original not in files and original.is_absolute() and path.startswith('/'):
            return match[0]
        linked = os.path.relpath(files.get(original, original), dest.parent) + marker + fragment
        if ' ' in linked or match[2].startswith('<'):
            linked = '<' + linked + '>'
        return match[1] + linked

    fence = ''
    rendered = []
    for line in body.splitlines(keepends=True):
        stripped = line.lstrip()
        if fence:
            if stripped.startswith(fence):
                fence = ''
        elif stripped.startswith(('```', '~~~')):
            fence = stripped[:3]
        elif '](' in line:
            line = LINK.sub(replacement, line)
        rendered.append(line)
    return ''.join(rendered)


def write(dest, data, mode=0o644, stamp=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            if stamp is not None:
                os.utime(stream.fileno(), ns=(stamp, stamp))
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


def publish():
    LOG.mkdir(parents=True, exist_ok=True)
    files = documents()
    for src, dest in files.items():
        try:
            stat = src.stat()
            if dest.is_file() and dest.stat().st_mtime_ns == stat.st_mtime_ns:
                continue
            with src.open('rb') as stream:
                stat = os.fstat(stream.fileno())
                data = stream.read()
        except FileNotFoundError:
            # Optional future result or status being replaced by its producer.
            continue
        if dest.suffix == '.md':
            data = update_links(data.decode(), src, dest, files).encode()
        write(dest, data, stat.st_mode & 0o666, stat.st_mtime_ns)

    index = LOG / 'CATALOG.md'
    rows = ['# FORE 文档目录', '', '常用入口见 [首页](README.md)。', '']
    paths = {dest.relative_to(LOG) for dest in files.values() if dest.is_file()}
    published = len(paths)
    paths.update(p.relative_to(LOG) for p in LOG.glob('*.md') if p != index)
    for path in sorted(paths):
        label = path.as_posix()
        rows.append(f'- [{label}](<{label}>)')
    catalog = ('\n'.join(rows) + '\n').encode()
    if not index.exists() or index.read_bytes() != catalog:
        write(index, catalog)
    return published


def refresh_wrist():
    wrist_full = WRIST / 'full50_20261120'
    if (wrist_full / 'REGISTRATION.json').is_file():
        subprocess.run([sys.executable, '-B', str(wrist_full / 'report.py')], check=True, timeout=120)


def refresh(*, update_wrist=True):
    runtime = HERE / 'runtime'
    runtime.mkdir(exist_ok=True)
    with (runtime / 'fore_log.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if update_wrist:
            refresh_wrist()
        count = publish()
        # The two Spatial cells can only change when a result is added/replaced.
        spatial = LIBERO / 'refresh_plus_spatial_report.py'
        sources = [spatial, LIBERO / 'eval_plus/scenes.json']
        for model in ('bottleneck', 'official'):
            sources.append(LIBERO / 'eval_plus' / model / 'libero_spatial')
        revision = ','.join(str(p.stat().st_mtime_ns) if p.exists() else '-' for p in sources)
        memo = runtime / 'fore_log_spatial_revision'
        if not (LOG / 'LIBERO_PLUS_SPATIAL_COMPARE.md').exists() or not memo.exists() or memo.read_text() != revision:
            subprocess.run([sys.executable, '-B', str(spatial)], check=True, timeout=60)
            write(memo, revision.encode(), 0o600)
        return count


if __name__ == '__main__':
    print(refresh())
