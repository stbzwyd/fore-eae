"""Route only not-yet-started H20 outputs to shared NFS; never move old data."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import socket

MIRROR = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
FUTURE = ('obj14_control_4000', 'obj14_aux03_4000', 'obj14_aux03_9000')


def routes():
    paths = []
    for exp in ('craft_20261101_obj14_fmonly_s42', 'craft_20261102_obj14_aux03_s42'):
        paths.append('checkpoints/pi05_aloha_full_base/' + exp)
    paths.extend('transfers/craft_tuning_20261103/staging/' + key for key in FUTURE)
    for key in ('obj14_full_9000', *FUTURE):
        for kind, rep in (('e0', 0), ('e0', 1), ('e1', 0)):
            name = f'craftdev_20261101_{key}_{kind}_r{rep}'
            paths.append('eval/craft_h20_20261101/runtime/attempts/' + name)
            paths.extend('eval/results/' + name + suffix for suffix in ('', '_retry1', '_retry2'))
    paths.append('validation/cmdchan_20261103')
    return [(MIRROR / p, SHARED / p) for p in paths]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if socket.gethostname() != 'dsw-256313-7c5577578f-l44qk':
        raise RuntimeError('H20-4 route installation only')
    if shutil.disk_usage('/data/yandong_claude_xfer').free < 150 * 1024**3:
        raise RuntimeError('Shared disk below existing 150 GiB reserve')
    decisions = []
    for old, new in routes():
        if os.path.lexists(old):
            if old.is_symlink() and old.resolve() == new.resolve():
                status = 'ALREADY_ROUTED'
            else:
                raise RuntimeError('Preserve existing path; route not installed: ' + str(old))
        else:
            status = 'CREATE_ROUTE'
        if new.exists() and (not new.is_dir() or any(new.iterdir())) and status != 'ALREADY_ROUTED':
            raise RuntimeError('New shared target is occupied: ' + str(new))
        decisions.append(dict(logical_mirror=str(old), physical_shared=str(new), status=status))
    if args.apply:
        for row in decisions:
            if row['status'] == 'ALREADY_ROUTED':
                continue
            old, new = Path(row['logical_mirror']), Path(row['physical_shared'])
            new.mkdir(parents=True, exist_ok=True)
            old.parent.mkdir(parents=True, exist_ok=True)
            old.symlink_to(new, target_is_directory=True)
        for row in decisions:
            if Path(row['logical_mirror']).resolve() != Path(row['physical_shared']).resolve():
                raise RuntimeError('Readback failed: ' + row['logical_mirror'])
    proof = dict(status='DEPLOYED' if args.apply else 'PLAN',
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 host=socket.gethostname(), routes=decisions,
                 existing_full9000_checkpoint_and_staging='UNCHANGED_IN_FLIGHT',
                 training_or_eval_processes_changed=False)
    if args.apply:
        dest=SHARED/'transfers/h20_shared_routes_20261103'
        dest.mkdir(parents=True, exist_ok=True)
        filename=dest/('DEPLOYMENT_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
        with filename.open('x') as f:
            json.dump(proof, f, indent=2)
        proof['receipt'] = str(filename)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
