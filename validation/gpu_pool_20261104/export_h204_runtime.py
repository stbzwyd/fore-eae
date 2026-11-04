"""Copy only H20 simulation runtime to shared NFS; never mutate/remove the source."""
import argparse
import ctypes
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import time

SHARED = Path('/data/yandong_claude_xfer/fore_eae')
SOURCE = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace')
DEST = SHARED/'runtime_workspace_20261104'
STATE = SHARED/'validation/gpu_pool_20261104/runtime_export'
POOL = SHARED/'validation/gpu_pool_20261104'
E_REL = Path('fore/v2/runs/20261020_eae')


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def acl_add(path, users, default=False):
    """Add named users without widening other users; preserve existing entries."""
    path = Path(path)
    if path.is_symlink():
        return
    lib = ctypes.CDLL('libacl.so.1', use_errno=True)
    lib.acl_get_file.argtypes = [ctypes.c_char_p, ctypes.c_int]; lib.acl_get_file.restype = ctypes.c_void_p
    lib.acl_to_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ssize_t)]; lib.acl_to_text.restype = ctypes.c_void_p
    lib.acl_from_text.argtypes = [ctypes.c_char_p]; lib.acl_from_text.restype = ctypes.c_void_p
    lib.acl_set_file.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]; lib.acl_set_file.restype = ctypes.c_int
    lib.acl_free.argtypes = [ctypes.c_void_p]; lib.acl_free.restype = ctypes.c_int
    kind = 0x4000 if default else 0x8000
    obj = lib.acl_get_file(os.fsencode(path), kind)
    text = ''
    if obj:
        length = ctypes.c_ssize_t()
        pointer = lib.acl_to_text(obj, ctypes.byref(length))
        if pointer:
            text = ctypes.string_at(pointer, length.value).decode(); lib.acl_free(pointer)
        lib.acl_free(obj)
    entries = {}
    for line in text.splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            tag, qualifier, perms = line.split(':')
            entries[(tag, qualifier)] = perms.strip()
    def perms(bits):
        return ''.join(c if bits & b else '-' for c,b in [('r',4),('w',2),('x',1)])
    mode = stat.S_IMODE(path.stat().st_mode)
    if not entries:
        entries = {('user',''):perms((mode>>6)&7), ('group',''):perms((mode>>3)&7), ('other',''):perms(mode&7)}
    for uid, access in users.items():
        entries[('user', str(uid))] = access
    mask = set(entries.get(('mask',''), entries[('group','')]))
    for access in users.values():
        mask.update(access)
    entries[('mask','')] = ''.join(c if c in mask else '-' for c in 'rwx')
    value = '\n'.join(':'.join([tag, qualifier, access]) for (tag,qualifier),access in entries.items())+'\n'
    obj = lib.acl_from_text(value.encode())
    if not obj:
        raise OSError(ctypes.get_errno(), 'acl_from_text', str(path))
    try:
        if lib.acl_set_file(os.fsencode(path), kind, obj):
            raise OSError(ctypes.get_errno(), 'acl_set_file', str(path))
    finally:
        lib.acl_free(obj)


def shared_permissions():
    """Writable only where scene workers/node controllers produce new outputs."""
    writable = [POOL/'nodes/h20-1', POOL/'requests', POOL/'scenes',
                POOL/'host_gpu_locks/dsw-256308-895bf55d5-cv7pl', POOL/'scene_claims']
    scene_roots = [SHARED/'validation/scaleup_20261104_early_h20/fresh_scenes',
                   SHARED/'validation/hard8_20261104_h20/fresh_scenes']
    changed = []
    for root in writable:
        root.mkdir(parents=True, exist_ok=True)
        for folder, dirs, files in os.walk(root):
            path = Path(folder)
            acl_add(path, {1017:'rwx'}); acl_add(path, {1017:'rwx'}, default=True)
            changed.append(str(path))
            for name in files:
                path = Path(folder)/name
                if not path.is_symlink():
                    acl_add(path, {1017:'rw-'})
    for root in scene_roots:
        root.mkdir(parents=True, exist_ok=True)
        # Existing result/cache files remain untouched. Directory/default ACLs
        # permit newly claimed candidates and atomic metadata replacement.
        for folder, dirs, files in os.walk(root):
            path = Path(folder)
            acl_add(path, {1016:'rwx',1017:'rwx'})
            acl_add(path, {1016:'rwx',1017:'rwx'}, default=True)
            changed.append(str(path))
            for name in files:
                if name.endswith('.lock'):
                    acl_add(path/name, {1016:'rw-',1017:'rw-'})
    official = POOL/'nodes/h20-1/logs/official'
    official.mkdir(parents=True, exist_ok=True)
    acl_add(official, {1017:'rwx'}); acl_add(official, {1017:'rwx'}, default=True)
    atomic(STATE/'ACL.json', dict(status='COMPLETE', uid=1017, directory_count=len(changed),
                                directories=changed, existing_result_files_changed=False, utc=utc()))


def copy_path(relative, excludes=()):
    source, dest = SOURCE/relative, DEST/relative
    if not source.exists() and not source.is_symlink():
        raise FileNotFoundError(str(source))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir() and not source.is_symlink():
        def ignore(folder, names):
            ignored = {'.git', '__pycache__'} & set(names)
            if Path(folder) == source:
                ignored.update(set(excludes) & set(names))
            return ignored
        shutil.copytree(source, dest, symlinks=True, dirs_exist_ok=True, ignore=ignore)
    elif source.is_symlink():
        target = os.readlink(source)
        if os.path.lexists(dest):
            if not dest.is_symlink() or os.readlink(dest) != target:
                raise RuntimeError('Existing destination differs: '+str(dest))
        else:
            dest.symlink_to(target)
    else:
        shutil.copy2(source, dest)


def copy_small():
    # RoboTwin's data/ contains importable helpers as well as potential datasets.
    # Preserve only its top-level/package Python code; no rollout data traversal.
    source_data = SOURCE/'fore/benchmarks/RoboTwin2/data'
    packages = [source_data]
    while packages:
        package = packages.pop()
        for path in package.glob('*.py'):
            copy_path(path.relative_to(SOURCE))
        packages.extend(p for p in package.iterdir() if p.is_dir() and (p/'__init__.py').is_file())
    relative = 'fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
    (DEST/relative/'logs').mkdir(parents=True, exist_ok=True)
    for path in [*(SOURCE/relative).glob('*.py'), SOURCE/relative/'official_eval_contract.json']:
        copy_path(path.relative_to(SOURCE))
    for relative in [str(E_REL/'eval'), str(E_REL/'validation/scaleup_20261104'),
                     str(E_REL/'eval/hard8_20261104'), str(E_REL/'eval/craft_h20_20261101'),
                     str(E_REL/'training/scaleup_20261104'), str(E_REL/'training/craft_20261031')]:
        parent = SOURCE/relative
        for pattern in ('*.py','*.json'):
            for path in parent.glob(pattern):
                copy_path(path.relative_to(SOURCE))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true')
    parser.add_argument('--acl-only',action='store_true'); args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(source=str(SOURCE), destination=str(DEST), copy_only=True,
            training_data_and_checkpoints_excluded=True))); return
    assert socket.gethostname() == 'dsw-256313-7c5577578f-l44qk'
    assert os.getuid() == 1016
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE/'copy.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            shared_permissions()
        except OSError as exc:
            if exc.errno not in (38, 95):
                raise
            atomic(STATE/'ACL_UNSUPPORTED.json', dict(status='ACL_UNSUPPORTED', error=repr(exc),
                copy_continues=True, fallback='Separate targeted shared-group permissions; no global chmod', utc=utc()))
            print('NFS does not support POSIX ACL; continuing the independent runtime copy.', flush=True)
        if args.acl_only:
            return
        if (STATE/'READY.json').exists():
            return
        DEST.mkdir(parents=True, exist_ok=True)
        try:
            acl_add(DEST, {1017:'r-x'}); acl_add(DEST, {1017:'r-x'}, default=True)
        except OSError as exc:
            if exc.errno not in (38, 95):
                raise
        atomic(STATE/'STARTED.json', dict(pid=os.getpid(), source=str(SOURCE), destination=str(DEST),
                host=socket.gethostname(), utc=utc(), source_mutated=False, deletes_allowed=False))
        small = [('fore/benchmark_smoke/pylibs',()), ('fore/starvla',()),
                 ('fore/v2/runs/20261010_v14_benchmarks',()),
                 ('fore/v2/runs/20260929_method_pilot/feedback_keep_strength_cohort_v1/runtime',()),
                 ('fore/v2/tools/python',())]
        packages = ['torch','triton','nvidia','torchvision','torchgen','functorch','cusparselt']
        large = [('fore/benchmarks/envs/robotwin-sim',()), ('shared/envs/libero-a100',())]
        large += [('shared/envs/starvla-a100/lib/python3.10/site-packages/'+p,()) for p in packages]
        large += [('shared/envs/cuda-12.4',()), ('fore/benchmarks/RoboTwin2',('data','logs','_hf'))]
        copy_small()
        for index,(relative, excludes) in enumerate(small+large):
            before=time.time()
            atomic(STATE/'CURRENT.json', dict(phase='COPY', index=index, relative=relative, utc=utc()))
            copy_path(relative, excludes)
            row=dict(relative=relative, elapsed_s=time.time()-before, utc=utc(), status='COMPLETE')
            atomic(STATE/f'part{index:02d}.json',row)
            print(json.dumps(row),flush=True)
        # Every symlink is preserved, including the H20-specific compiled cuRobo
        # modules inside the actual runtime trees. No source file is modified.
        atomic(STATE/'READY.json', dict(status='READY', destination=str(DEST), source=str(SOURCE),
            utc=utc(), training_data_copied=False, checkpoints_copied=False, source_mutated=False,
            source_h20_curobo_binaries_preserved=True))
        atomic(STATE/'CURRENT.json', dict(phase='READY', utc=utc()))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        import traceback
        if STATE.exists():
            atomic(STATE/f'FAILURE_{time.time_ns()}.json', dict(error=traceback.format_exc(), utc=utc()))
        raise
