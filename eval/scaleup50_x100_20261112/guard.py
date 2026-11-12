"""A held registration cannot start GPUs; main_rest always gets the next slot."""
from protocol import E, W, read, sha


def released():
    receipt = read(W / 'DISPATCH_RELEASE.json')
    return bool(receipt.get('release') and receipt.get('manifest_sha256') == sha(W / 'MANIFEST.json')
                and read(W / 'CPU_CHECK.json').get('status') == 'PASS')


def confirmation_ready():
    return read(W / 'SELECTION_RULE.json').get('status') == 'FROZEN_BEFORE_CONFIRM80'


def mainrest_blockers(host, phase):
    root = E / 'validation/core_mainrest480_20261112'
    blockers = []
    for job in read(root / 'MANIFEST.json').get('jobs', []):
        if job.get('assigned_host') != host:
            continue
        status, _ = phase(root, job)
        if status in ('PENDING', 'WAIT_CHECKPOINT', 'WAIT_VERIFIED_CHECKPOINT'):
            blockers.append(job['name'])
    return blockers


def check_launch(descriptor, host, phase):
    assert host != 'h20-3', 'H20-3 closed to new GPU work'
    assert released(), 'Registered but dispatch not explicitly released'
    assert not mainrest_blockers(host, phase), 'Core main_rest has dispatch priority'
    if descriptor['stage'] == 'confirm80':
        assert confirmation_ready(), 'First20-only selection rule must be frozen before confirmation launch'
