"""Fresh hard work yields only to an immediately available training group."""
import datetime
import json
from pathlib import Path
import time

SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
WORK = SHARED/'validation/hard8_20261104_h20/elastic_20261105'


def pending(now=None):
    try:
        value = json.loads((WORK/'READY_PENDING.json').read_text())
        age = (time.time() if now is None else now)-datetime.datetime.fromisoformat(value['utc']).timestamp()
        return bool(-60 <= age < 180 and value.get('ready') and value.get('pending_jobs', 0) > 0)
    except (OSError, ValueError, KeyError, TypeError):
        return False
