"""Shared account-profile cooldown, independent of concurrency slots.

It records local scheduling state, never an HTTP response cache. No automatic
retry, fallback, request-budget reset or credential copy occurs here.
"""
from contextlib import contextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime
import fcntl
import json
import math
import os
from pathlib import Path
import time


def retry_delay(header,now):
    if not isinstance(header,str) or not header.strip():return None
    header=header.strip()
    if header.isascii() and header.isdecimal():
        try:delay=float(header)
        except ValueError:return None
        return delay if math.isfinite(delay) else None
    try:
        value=parsedate_to_datetime(header)
        if value.tzinfo is None:value=value.replace(tzinfo=timezone.utc)
        return max(0.,value.timestamp()-now)
    except (ValueError,TypeError,OverflowError):return None


@contextmanager
def state(profile):
    profile=Path(profile)
    fd=os.open(profile/'rate_limit.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=profile/'rate_limit.json'
        if p.is_symlink():raise ValueError('Cooldown state cannot be a symlink')
        value=json.loads(p.read_text()) if p.exists() else {}
        yield p,value


def remaining(profile,*,now=None):
    now=time.time() if now is None else now
    with state(profile) as (_,value):
        return max(0.,value.get('until_unix_s',0)-now)


def rejected(profile,header,*,now=None):
    now=time.time() if now is None else now
    delay=retry_delay(header,now)
    with state(profile) as (p,old):
        # A burst of concurrent rejections is one backoff generation, not N
        # independent attempts that immediately amplify the delay N times.
        active=old.get('until_unix_s',0)>now
        level=old.get('backoff_generation',0)+(0 if active else 1)
        fallback=min(3600.,60.*2**min(max(0,level-1),6))
        until=(old['until_unix_s'] if active and delay is None else
            max(old.get('until_unix_s',0),now+(delay if delay is not None else fallback)))
        value=dict(until_unix_s=until,backoff_generation=level,
            retry_after_present=delay is not None,updated_unix_s=now,
            policy='Honor valid Retry-After; otherwise shared60s exponential backoff capped3600s. No automatic HTTP replay.')
        p.write_text(json.dumps(value,sort_keys=True))
        return dict(value,remaining_s=max(0.,until-now))


def completed(profile):
    with state(profile) as (p,old):
        # Success from an earlier in-flight request must not clear a newer
        # account-wide429. Only reset the backoff after its window has elapsed.
        if old.get('until_unix_s',0)<=time.time():
            p.write_text(json.dumps(dict(until_unix_s=0.,backoff_generation=0)))
