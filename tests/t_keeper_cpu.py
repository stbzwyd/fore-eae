import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'eval'))
import g4_keeper as k


class Tests(unittest.TestCase):
    def test_identity_matches_only_exact_original(self):
        old = dict(pid=7, start_ticks=8, uid=9, argv=['a'])
        self.assertTrue(k.same_process(old, dict(old, state='S')))
        for change in [dict(pid=10), dict(start_ticks=10), dict(uid=10), dict(argv=['b']), dict(state='Z')]:
            current = dict(old, state='S'); current.update(change)
            self.assertFalse(k.same_process(old, current))

    def test_missing_heartbeat_has_startup_grace(self):
        self.assertEqual(k.heartbeat_age('/does-not-exist', 100, 110), 10)

    def test_invalid_heartbeat_does_not_extend_deadline(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'hb';p.write_text('bad');os.utime(p,(200,200))
            self.assertEqual(k.heartbeat_age(p, 100, 210), 110)

    def test_valid_old_heartbeat_does_not_defeat_new_start_grace(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'hb';p.write_text('{}');os.utime(p,(90,90))
            self.assertEqual(k.heartbeat_age(p, 100, 110), 10)
            os.utime(p,(108,108))
            self.assertEqual(k.heartbeat_age(p, 100, 110), 2)

    def test_restart_window_boundary(self):
        self.assertEqual(k.recent_restarts([0,1,3600], 3600), [1,3600])

    def test_rewritten_status_does_not_refresh_embedded_stale_heartbeat(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'hb';p.write_text(json.dumps({'heartbeat_utc':110,'observed_utc':200}))
            os.utime(p,(200,200))
            self.assertEqual(k.heartbeat_age(p,100,210),100)

    def test_never_signal_reused_pid(self):
        old = dict(pid=7,start_ticks=8,uid=os.getuid(),argv=['a'])
        with patch.object(k,'identity',return_value=dict(old,start_ticks=9)), patch.object(k.os,'pidfd_open') as op:
            self.assertFalse(k.signal_exact(old, 15));op.assert_not_called()

    def test_never_signal_foreign_user(self):
        with self.assertRaises(ValueError):k.signal_exact(dict(uid=os.getuid()+1),15)

    def test_rechecks_identity_after_pidfd_open(self):
        old=dict(pid=7,start_ticks=8,uid=os.getuid(),argv=['a'])
        with patch.object(k,'identity',side_effect=[old,dict(old,start_ticks=9)]),patch.object(k.os,'pidfd_open',return_value=99),patch.object(k.os,'close'),patch.object(k.signal,'pidfd_send_signal') as send:
            self.assertFalse(k.signal_exact(old,15));send.assert_not_called()

    def test_discovery_recovers_pre_receipt_orphan(self):
        own=dict(pid=1,start_ticks=8,uid=os.getuid(),state='S',argv=['service'])
        with patch.object(k.Path,'iterdir',return_value=[Path('/proc/1')]),patch.object(k,'identity',return_value=own):
            self.assertEqual(k.find_owned_service(['service']),own)

    def test_discovery_refuses_multiple_services(self):
        own=dict(pid=1,start_ticks=8,uid=os.getuid(),state='S',argv=['service'])
        with patch.object(k.Path,'iterdir',return_value=[Path('/proc/1'),Path('/proc/2')]),patch.object(k,'identity',return_value=own):
            with self.assertRaises(ValueError):k.find_owned_service(['service'])


if __name__ == '__main__':unittest.main()
