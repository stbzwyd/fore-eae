"""Per-host admission for new GPU work; never interrupts existing workers."""
from __future__ import annotations

import datetime as dt
import json
import socket
from pathlib import Path

BEIJING = dt.timezone(dt.timedelta(hours=8), name="Asia/Shanghai")
POLICY_PATH = Path(__file__).with_name("admission_policy.json")
DEFAULT = {"timezone": "Asia/Shanghai", "start": "22:00", "end": "08:00"}
HOSTS = {
    "a100-1": "deepx-a100-40g-1", "a100-2": "deepx-a100-40g-2",
    "a100-3": "deepx-a100-40g-3",
    "h20-1": "dsw-256308-895bf55d5-cv7pl", "h20-2": "dsw-256309-594799c9bb-hrf9t",
    "h20-3": "dsw-256310-866b558db4-kvnfm", "h20-4": "dsw-256313-7c5577578f-l44qk",
}


def _minute(value):
    hour, minute = map(int, value.split(":"))
    if not 0 <= hour < 24 or not 0 <= minute < 60:
        raise ValueError("Invalid admission time")
    return hour * 60 + minute


def decision(now=None, *, policy=None, host_key=None):
    """Read policy on every admission, including after a GPU lock is acquired.

    Missing config retains the user's night-only default. An invalid config
    denies new admission; it never interrupts or kills a live worker.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Admission time must include its timezone")
    local = now.astimezone(BEIJING)
    host_key = host_key or next((key for key, name in HOSTS.items() if name == socket.gethostname()), "unknown")
    try:
        if policy is None:
            policy = json.loads(POLICY_PATH.read_text()) if POLICY_PATH.exists() else DEFAULT
        if policy.get("timezone", "Asia/Shanghai") != "Asia/Shanghai":
            raise ValueError("This policy is explicitly in Beijing time")
        start, end = _minute(policy["start"]), _minute(policy["end"])
        if start == end:
            raise ValueError("An all-day admission window is not authorized")
        modes = policy.get("host_modes", {})
        if not isinstance(modes, dict) or any(key not in HOSTS or value not in {"all_day", "night", "paused"}
                                              for key, value in modes.items()):
            raise ValueError("Unknown host or invalid per-host mode")
        mode = modes.get(host_key, "night")
        temporary = policy.get("temporary_windows", {}).get(host_key)
        if mode == "night" and temporary:
            opening = dt.datetime.fromisoformat(temporary["start"])
            closing = dt.datetime.fromisoformat(temporary["end"])
            if opening.tzinfo is None or closing.tzinfo is None or closing <= opening:
                raise ValueError("Temporary admission requires bounded timezone-aware dates")
            if opening <= now < closing:
                return dict(allowed=True, reason="ALLOWED_TEMPORARY_USER_WINDOW",
                            host_key=host_key, mode=mode, timezone="Asia/Shanghai",
                            window=f"临时至{closing.astimezone(BEIJING).isoformat()}",
                            at_beijing=local.isoformat(), next_open_beijing=None,
                            next_boundary_beijing=closing.astimezone(BEIJING).isoformat(),
                            seconds_until_open=0, authorized_by=temporary.get("authorized_by"),
                            existing_work="finish naturally; no preemption", policy_path=str(POLICY_PATH))
        if mode in {"all_day", "paused"}:
            allowed = mode == "all_day"
            return dict(allowed=allowed, reason="ALLOWED_ALL_DAY" if allowed else "PAUSED_NEW_ALLOCATIONS",
                        host_key=host_key, mode=mode, timezone="Asia/Shanghai", window="全天" if allowed else "暂停新派工",
                        at_beijing=local.isoformat(), next_open_beijing=None, next_boundary_beijing=None,
                        seconds_until_open=0 if allowed else None, existing_work="finish naturally; no preemption",
                        policy_path=str(POLICY_PATH))
        minute = local.hour * 60 + local.minute
        allowed = (minute >= start or minute < end) if start > end else start <= minute < end
        opening = local.replace(hour=start // 60, minute=start % 60, second=0, microsecond=0)
        if opening <= local:
            opening += dt.timedelta(days=1)
        closing = local.replace(hour=end // 60, minute=end % 60, second=0, microsecond=0)
        if closing <= local:
            closing += dt.timedelta(days=1)
        return dict(allowed=allowed, reason="ALLOWED_NIGHT_WINDOW" if allowed else "WAIT_NIGHT_WINDOW",
                    host_key=host_key, mode=mode,
                    timezone="Asia/Shanghai", window=f"{policy['start']}–{policy['end']}",
                    at_beijing=local.isoformat(), next_open_beijing=None if allowed else opening.isoformat(),
                    next_boundary_beijing=(closing if allowed else opening).isoformat(),
                    seconds_until_open=0 if allowed else max(0, (opening - local).total_seconds()),
                    existing_work="finish naturally; no preemption", policy_path=str(POLICY_PATH))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(allowed=False, reason="INVALID_ADMISSION_POLICY", error=str(exc),
                    host_key=host_key,
                    timezone="Asia/Shanghai", at_beijing=local.isoformat(),
                    next_open_beijing=None, existing_work="finish naturally; no preemption",
                    policy_path=str(POLICY_PATH))


def allow_new_work():
    return decision()["allowed"]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=list(HOSTS))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    print(json.dumps({key: decision(host_key=key) for key in HOSTS} if args.all else decision(host_key=args.host),
                     ensure_ascii=False, indent=2))
