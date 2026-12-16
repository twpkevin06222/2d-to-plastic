"""GLB container helpers: read and write the glTF JSON (node extras) without touching buffers."""

import json
import struct
from typing import Any

JSON_CHUNK, BIN_CHUNK = 0x4E4F534A, 0x004E4942


def glb_json(glb: bytes) -> dict[str, Any]:
    magic, _, _ = struct.unpack_from("<4sII", glb)
    length, kind = struct.unpack_from("<II", glb, 12)
    if magic != b"glTF" or kind != JSON_CHUNK:
        raise ValueError("not a GLB file")
    data: dict[str, Any] = json.loads(glb[20 : 20 + length])
    return data


def with_node_extras(glb: bytes, extras: dict[str, dict[str, Any]]) -> bytes:
    """Return the GLB with `extras` set on the nodes named by the keys."""
    doc = glb_json(glb)
    (length,) = struct.unpack_from("<I", glb, 12)
    rest = glb[20 + length :]  # the BIN chunk, unchanged
    for node in doc.get("nodes", []):
        if node.get("name") in extras:
            node["extras"] = extras[node["name"]]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)  # JSON chunk is space-padded to 4 bytes
    body = struct.pack("<II", len(js), JSON_CHUNK) + js + rest
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body
