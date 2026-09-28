"""Small bounded JSON transport helpers for the HoudiniLens TCP bridge.

New peers use a four-byte network-order length followed by UTF-8 JSON. The
decoder also accepts the historical unframed JSON stream. Legacy streams are
incrementally decoded with JSONDecoder.raw_decode, so adjacent documents are
handled without waiting for EOF.
"""

import json
import struct


DEFAULT_MAX_FRAME = 64 * 1024 * 1024
DEFAULT_MAX_BUFFER = DEFAULT_MAX_FRAME + 4


def encode_frame(value, max_frame=DEFAULT_MAX_FRAME):
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    if len(payload) > max_frame:
        raise ValueError("JSON message exceeds maximum frame size")
    return struct.pack("!I", len(payload)) + payload


class JsonStreamDecoder:
    """Incrementally decode framed JSON, or legacy raw JSON on first byte '{'."""

    def __init__(self, max_frame=DEFAULT_MAX_FRAME, max_buffer=DEFAULT_MAX_BUFFER):
        self.max_frame = max_frame
        self.max_buffer = max_buffer
        self.buffer = bytearray()
        self.mode = None

    def feed(self, data):
        if data:
            if len(self.buffer) + len(data) > self.max_buffer:
                raise ValueError("JSON receive buffer exceeds maximum size")
            self.buffer.extend(data)
        decoded = []
        if self.mode is None and self.buffer:
            # Historical clients always begin with an object. A leading zero
            # in a length prefix selects framed mode.
            self.mode = "legacy" if self.buffer[0] in (ord("{"), ord("[")) else "framed"
        while self.buffer:
            if self.mode == "framed":
                if len(self.buffer) < 4:
                    break
                length = struct.unpack("!I", self.buffer[:4])[0]
                if length > self.max_frame:
                    raise ValueError("JSON frame exceeds maximum size")
                if len(self.buffer) < length + 4:
                    break
                payload = bytes(self.buffer[4:4 + length])
                del self.buffer[:4 + length]
                decoded.append(json.loads(payload.decode("utf-8")))
            else:
                try:
                    text = bytes(self.buffer).decode("utf-8")
                except UnicodeDecodeError as exc:
                    if exc.reason == "unexpected end of data" and exc.end == len(self.buffer):
                        break
                    raise ValueError("Invalid UTF-8 in legacy JSON stream") from exc
                stripped = text.lstrip()
                prefix_bytes = len(text) - len(stripped)
                if prefix_bytes:
                    del self.buffer[:len(text[:prefix_bytes].encode("utf-8"))]
                    continue
                try:
                    value, end = json.JSONDecoder().raw_decode(text)
                except json.JSONDecodeError as exc:
                    # Most parse errors can be completed by the next TCP read.
                    if exc.pos >= len(text) - 1 or exc.msg in ("Unterminated string starting at", "Expecting value", "Expecting ':' delimiter", "Expecting ',' delimiter"):
                        break
                    # Invalid legacy data should not accumulate indefinitely.
                    raise ValueError("Invalid legacy JSON message") from exc
                consumed = len(text[:end].encode("utf-8"))
                del self.buffer[:consumed]
                decoded.append(value)
        if len(self.buffer) > self.max_buffer:
            raise ValueError("JSON receive buffer exceeds maximum size")
        return decoded
