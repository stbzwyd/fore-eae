"""CPU-only fixture; never invokes models, simulators or GPU tools."""
import datetime
import json
import os
from pathlib import Path
import sys
import time

p=Path(sys.argv[1])
while True:
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(dict(heartbeat_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid())))
    q.replace(p)
    time.sleep(.1)
