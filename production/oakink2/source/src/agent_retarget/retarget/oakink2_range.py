"""Read large official training inputs across the loopback tunnel in bounded ranges."""
import os
import http.client
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener


def ranged_bytes(endpoint, name, retries=6, limit=None):
    if os.environ.get("OAKINK2_LOCAL_ONLY", "1") == "1":
        raise FileNotFoundError("Requested dataset input is unavailable locally")
    url = 'http://localhost:' + str(int(os.environ['RODEX_DATA_PORT'])) + '/' + endpoint + '/' + quote(name, safe='/')
    token = (Path(os.environ['RODEX_DATA_TOKEN_FILE'])).read_text().strip()
    opener = build_opener(ProxyHandler({}))
    data = bytearray()
    total = None
    while total is None or len(data) < total:
        start = len(data)
        end = start + 4 * 1024 * 1024 - 1
        if total is not None:
            end = min(total - 1, end)
        if limit is not None:
            end = min(end, limit-1)
        request = Request(url, headers={'Range': f'bytes={start}-{end}', 'Authorization': 'Bearer ' + token})
        for attempt in range(retries):
            try:
                with opener.open(request, timeout=30) as response:
                    if response.status == 200 and start == 0:
                        return response.read(limit)
                    header = response.headers.get('Content-Range', '')
                    span = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', header)
                    if response.status != 206 or not span:
                        raise ValueError('Missing official source range')
                    first, last, size = map(int, span.groups())
                    if first != start or last != min(end, size-1) or size <= start or total not in (None,size):
                        raise ValueError('Inconsistent official source range')
                    total = size
                    try:
                        while len(data) <= last:
                            amount = min(65536, last + 1 - len(data))
                            chunk = response.read1(amount)
                            if not chunk:
                                raise http.client.IncompleteRead(b'', last + 1 - len(data))
                            data.extend(chunk)
                    except (http.client.IncompleteRead, ConnectionError, TimeoutError):
                        if len(data) == start:
                            raise
                    if limit is not None and len(data) >= limit:
                        return bytes(data)
                    break
            except (http.client.IncompleteRead, ConnectionError, TimeoutError, URLError) as exc:
                if getattr(exc, 'code', None) or attempt + 1 == retries:
                    raise
                time.sleep(min(5, 0.5 * (attempt+1)))
    return bytes(data)


def training_bytes(name, retries=6, limit=None):
    return ranged_bytes('training', name, retries=retries, limit=limit)

def archive_frame_bytes(name, offset, count, archive_bytes, retries=16):
    """Read just one indexed PNG and continue from the last received byte."""
    if os.environ.get("OAKINK2_LOCAL_ONLY", "1") == "1":
        raise FileNotFoundError("Requested dataset input is unavailable locally")
    if not 0 <= offset < offset + count <= archive_bytes:
        raise ValueError('Frame bytes outside the verified archive')
    url = 'http://localhost:' + str(int(os.environ['RODEX_DATA_PORT'])) + '/file/' + quote(name, safe='/')
    token = (Path(os.environ['RODEX_DATA_TOKEN_FILE'])).read_text().strip()
    opener = build_opener(ProxyHandler({}))
    data = bytearray()
    end = offset + count - 1
    stalled = 0
    while len(data) < count:
        start = offset + len(data)
        request = Request(url, headers={'Range': f'bytes={start}-{end}', 'Authorization': 'Bearer ' + token})
        try:
            with opener.open(request, timeout=25) as response:
                expected = f'bytes {start}-{end}/{archive_bytes}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('Frame range disagrees with the verified archive index')
                while len(data) < count:
                    chunk = response.read1(min(65536, count - len(data)))
                    if not chunk:
                        raise http.client.IncompleteRead(b'',count-len(data))
                    data.extend(chunk)
        except (http.client.IncompleteRead, ConnectionError, TimeoutError, URLError) as error:
            if getattr(error,'code',None) not in (None,429,502,503,504):
                raise
            stalled = 0 if len(data) > start - offset else stalled+1
            if stalled >= retries:
                raise
            time.sleep(min(4, .3 * (stalled+1)))
    return bytes(data)
