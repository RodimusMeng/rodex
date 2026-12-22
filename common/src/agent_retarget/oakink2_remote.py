"""Virtual read-only OakInk2 paths backed by the local range service."""

import os
import io
import json
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener


class OakInk2Remote:
    def __init__(self, path=''):
        self.path = PurePosixPath(path)

    def __truediv__(self, path):
        return type(self)(self.path / path)

    def resolve(self):
        return self

    def is_relative_to(self, root):
        return '..' not in self.path.parts and self.path.is_relative_to(root.path)

    @staticmethod
    def fetch(endpoint, name):
        if os.environ.get("OAKINK2_LOCAL_ONLY", "1") == "1":
            raise FileNotFoundError("Requested dataset input is unavailable locally")
        token = (Path(os.environ['RODEX_DATA_TOKEN_FILE'])).read_text().strip()
        url = 'http://localhost:' + str(int(os.environ['RODEX_DATA_PORT'])) + '/' + endpoint + '/' + quote(name, safe='/')
        req = Request(url, headers={'Authorization': 'Bearer ' + token})
        import http.client
        import time
        from urllib.error import HTTPError, URLError
        for attempt in range(5):
            try:
                with build_opener(ProxyHandler({})).open(req, timeout=90) as response:
                    return response.read()
            except HTTPError as error:
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                    raise
            except (http.client.IncompleteRead, ConnectionError, TimeoutError, URLError):
                if attempt == 4:
                    raise
            time.sleep(2 ** attempt)

    def read_bytes(self):
        return self.fetch('training', self.path.as_posix())

    def read_text(self):
        return self.read_bytes().decode('utf-8')

    def open(self, mode='rb'):
        if mode != 'rb':
            raise ValueError('The remote dataset is read-only')
        return io.BytesIO(self.read_bytes())

    def exists(self):
        try:
            self.read_bytes()
        except HTTPError as error:
            if error.code != 404:
                raise
            return False
        return True

    @staticmethod
    def image_info(name):
        return json.loads(OakInk2Remote.fetch('image-info', name))
