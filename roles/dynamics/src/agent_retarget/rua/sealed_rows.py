"""A lossless in-process representation for long, committed native histories.
The latest 64 rows stay live. History and the workbench always see a full row.
No new persistent state, request, transcript, shortcut or change to accepted evidence.
"""
import json


def _decode(raw):
    # The snapshot writer produced plain JSON. Handle unusual legacy literals,
    # huge integers and installations without the optional fast decoder as before.
    try:
        import msgspec
        return msgspec.json.decode(raw)
    except (ImportError, AttributeError, ValueError, TypeError, OverflowError, RecursionError):
        return json.loads(raw)


def _index(row):
    """Only the two internal scans in history.py have an indexed shortcut.
    All other callers, including every form of history lookup, receive the exact original.
    """
    calls = []
    for call in row.get("execution", {}).get("tool_calls", ()):
        name = call.get("name")
        fb = call.get("feedback", {})
        brief = {k:fb[k] for k in ("ok", "error") if k in fb}
        value = fb.get("value")
        if isinstance(value, dict):
            small = {k:value[k] for k in ("preflight_id", "candidate_reference_version") if k in value}
            for k in ("changes", "completed_replay"):
                if k in value:
                    small[k] = bool(value[k])
            if name == "read_source_operation":
                small["phase"] = {"id":(value.get("phase") or {}).get("id")}
                small["nodes"] = [{"phase":{"id":node.get("phase", {}).get("id")}} for node in value.get("nodes", [])]
            if name in ("request_operation_contact_images", "inspect_registered_source_view"):
                small["views"] = [{"image_sha256":x.get("image_sha256")} for x in value.get("views", ()) or value.get("candidates", ())]
            brief["value"] = small
        calls.append({"name":name, "feedback":brief})
    return {"execution":{"tool_calls":calls}}


class _Frame:
    __slots__ = ("data", "index")
    def __init__(self, data, index):
        # Some zstd builds reserve compressBound(n) even when len(data) is
        # small. Own exactly the returned byte count for this resident frame.
        self.data = memoryview(data).tobytes()
        self.index = index


class SessionRows(list):
    """Append-only during a role. Keep complete, already written UTF-8 JSON for the cold prefix."""
    def __init__(self):
        super().__init__()
        self.codec = None
        self.finished = False

    def extend(self, rows):
        if rows is not self:
            super().extend(rows)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(len(self)))]
        item = super().__getitem__(k)
        if isinstance(item, _Frame):
            # verify_checkpoint reads rows in parallel. Never share a decompressor across workers.
            import zstandard
            row = _decode(zstandard.ZstdDecompressor().decompress(item.data))
            if item.index is None:
                try:
                    item.index = _index(row)
                except (KeyError, TypeError, ValueError, AttributeError):
                    # Legacy entries retain the same full representation as the normal reader.
                    item.index = row
            return row
        return item

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __reversed__(self):
        return (self[i] for i in range(len(self)-1, -1, -1))

    def copy(self):
        return self[:]

    def scan(self):
        # Ordinary opens still index on load. During a verified epoch restore
        # the existing validation pass fills the index as it reads each record.
        return [
            (x.index if x.index is not None else self[i]) if isinstance(x, _Frame) else x
            for i, x in enumerate(list.__iter__(self))]

    def publish(self):
        # Never expose a private storage class to a hook or the caller.
        for i, x in enumerate(list.__iter__(self)):
            if isinstance(x, _Frame):
                self[i] = self[i]
        self.codec = None
        self.finished = True
        return list.__getitem__(self, slice(None))

    def emit(self, i, formatter):
        value = list.__getitem__(self, i)
        if isinstance(value, _Frame):
            return self.codec[1].decompress(value.data)
        raw = formatter(value).replace(b'\n', b'\n    ')
        if self.finished or len(self)<192 or i >= len(self)-64 or self.codec is False:
            return raw
        if self.codec is None:
            try:
                import zstandard
                self.codec = (zstandard.ZstdCompressor(level=1, write_checksum=True), zstandard.ZstdDecompressor())
            except (ImportError, AttributeError, TypeError, OSError):
                self.codec = False
                return raw
        # Cold packing is optional and can only replace a JSON-compatible, round-trippable record.
        try:
            index = _index(value)
            data = self.codec[0].compress(raw)
            if self.codec[1].decompress(data) == raw and _decode(raw) == value:
                self[i] = _Frame(data, index)
        except Exception:
            pass
        return raw


def restore(path, rows, *, materialize_on_verification=False):
    """Use the same decoder on individual JSON records. Indexing is strictly optional."""
    if not isinstance(rows, SessionRows) or rows or rows.finished or path.stat().st_size < 32 * 1024**2:
        return json.loads(path.read_bytes())
    data = path.read_bytes()
    try:
        import msgspec
        import zstandard
        outer = msgspec.json.decode(data, type=dict[str,msgspec.Raw])
        if bytes(outer['stage']) != b'"reference.native_operation"':
            raise ValueError('other stage')
        parts = msgspec.json.decode(outer["rounds"], type=list[msgspec.Raw])
        if len(parts) < 192 or rows or not data.startswith(b'{\n  "') or b'\n  "rounds": [\n    {' not in data:
            raise ValueError('ordinary history')
        result = {k:json.loads(bytes(s)) if k!="rounds" else rows for k,s in outer.items()}
        rows.codec = (zstandard.ZstdCompressor(level=1, write_checksum=True), zstandard.ZstdDecompressor())
        for i,raw in enumerate(parts):
            text = bytes(raw)
            if i>=len(parts)-64:
                rows.append(json.loads(text))
                continue
            index = None
            if materialize_on_verification:
                # The full checkpoint verifier consumes every row. Avoid an extra decode
                # and temporary expansion of the same history before that verification.
                if not text.startswith(b'{\n      "round": '+str(i).encode()+b',\n') or not text.endswith(b'\n    }'):
                    raise ValueError('legacy layout')
            else:
                row = msgspec.json.decode(text)
                if row.get('round') != i or not (text.startswith(b'{\n      "round": ') and text.endswith(b'\n    }')):
                    raise ValueError('legacy layout')
                index = _index(row)
            body = rows.codec[0].compress(text)
            if rows.codec[1].decompress(body) != text:
                raise ValueError('compression mismatch')
            rows.append(_Frame(body, index))
        return result
    except Exception:
        # No new recovery state or persistence. The original decoder remains authoritative.
        rows.clear()
        rows.codec = None
        return json.loads(data)

