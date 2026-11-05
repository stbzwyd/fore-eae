"""User-selected Beijing night window for NEW GPU work; never stops live work."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

BEIJING = dt.timezone(dt.timedelta(hours=8), name="Asia/Shanghai")
POLICY_PATH = Path(__file__).with_name("admission_policy.json")
DEFAULT = {"timezone": "Asia/Shanghai", "start": "22:00", "end": "08:00"}


def _minute(value):
    hour, minute = map(int, value.split(":"))
    if not 0 <= hour < 24 or not 0 <= minute < 60:
        raise ValueError("Invalid admission time")
    return hour * 60 + minute


def decision(now=None, *, policy=None):
    """Read policy on every admission, including after a GPU lock is acquired.

    Missing config retains the user's night-only default. An invalid config
    denies new admission; it never interrupts or kills a live worker.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Admission time must include its timezone")
    local = now.astimezone(BEIJING)
    try:
        if policy is None:
            policy = json.loads(POLICY_PATH.read_text()) if POLICY_PATH.exists() else DEFAULT
        if policy.get("timezone", "Asia/Shanghai") != "Asia/Shanghai":
            raise ValueError("This policy is explicitly in Beijing time")
        start, end = _minute(policy["start"]), _minute(policy["end"])
        if start == end:
            raise ValueError("An all-day admission window is not authorized")
        minute = local.hour * 60 + local.minute
        allowed = (minute >= start or minute < end) if start > end else start <= minute < end
        opening = local.replace(hour=start // 60, minute=start % 60, second=0, microsecond=0)
        if opening <= local:
            opening += dt.timedelta(days=1)
        closing = local.replace(hour=end // 60, minute=end % 60, second=0, microsecond=0)
        if closing <= local:
            closing += dt.timedelta(days=1)
        return dict(allowed=allowed, reason="ALLOWED_NIGHT_WINDOW" if allowed else "WAIT_NIGHT_WINDOW",
                    timezone="Asia/Shanghai", window=f"{policy['start']}–{policy['end']}",
                    at_beijing=local.isoformat(), next_open_beijing=None if allowed else opening.isoformat(),
                    next_boundary_beijing=(closing if allowed else opening).isoformat(),
                    seconds_until_open=0 if allowed else max(0, (opening - local).total_seconds()),
                    existing_work="finish naturally; no preemption", policy_path=str(POLICY_PATH))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(allowed=False, reason="INVALID_ADMISSION_POLICY", error=str(exc),
                    timezone="Asia/Shanghai", at_beijing=local.isoformat(),
                    next_open_beijing=None, existing_work="finish naturally; no preemption",
                    policy_path=str(POLICY_PATH))


def allow_new_work():
    return decision()["allowed"]


if __name__ == "__main__":
    print(json.dumps(decision(), ensure_ascii=False, indent=2))
