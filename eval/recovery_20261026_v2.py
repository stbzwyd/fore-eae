"""Recovery with admission for sibling-slot Vulkan contexts on physical GPU0.

SAPIEN puts a small graphics context on physical GPU0 even when CUDA runs on
GPU4-7. A graphics PID is allowed only if the same NVIDIA PID also computes on
a live, owned recovery slot. Unknown graphics and any selected compute block.
"""
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import recovery_20261026 as base


def available(rows, selected, sibling_gpus):
    allowed_graphics = {p['pid'] for r in rows if r['index'] in sibling_gpus
                        for p in r['processes'] if 'C' in p['type']}
    chosen = [r for r in rows if r['index'] in selected]
    if len(chosen) != len(selected):
        return False
    return all(r['memory_mb'] < 1024 and all(
        p['type'] == 'G' and p['pid'] in allowed_graphics for p in r['processes'])
        for r in chosen)


def sibling_slots(self):
    gpus = set()
    for p in self.args.state_dir.parent.glob('h*/heartbeat.json'):
        if p == self.args.status:
            continue
        try:
            v = json.loads(p.read_text())
            pid = v['pid']
            proc = Path('/proc')/str(pid)
            if proc.stat().st_uid != os.getuid():
                continue
            argv = [s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
            if not any(Path(a).name in ('recovery_20261026.py', 'recovery_20261026_v2.py') for a in argv):
                continue
            command = (v.get('active') or {}).get('command', [])
            if '--gpus' in command:
                gpus.update(map(int, command[command.index('--gpus')+1].split(',')))
        except (OSError, ValueError, KeyError, IndexError):
            continue
    return gpus - set(self.gpus)


def wait_gpus(self):
    while True:
        raw = subprocess.run(['nvidia-smi', '-q', '-x'], check=True, capture_output=True,
                             text=True, timeout=20).stdout
        rows = []
        for i, g in enumerate(ET.fromstring(raw).findall('gpu')):
            rows.append({'index': i,
                         'memory_mb': int(g.findtext('fb_memory_usage/used').split()[0]),
                         'processes': [{'pid': p.findtext('pid'), 'type': p.findtext('type')}
                                       for p in g.findall('processes/process_info')]})
        siblings = sibling_slots(self)
        if available(rows, set(self.gpus), siblings):
            return
        self.write('waiting_assigned_gpu_idle', selected=self.gpus,
                   sibling_gpus=sorted(siblings), gpu_inventory=rows)
        time.sleep(20)


if __name__ == '__main__':
    base.Recovery.wait_gpus = wait_gpus
    base.main()
