"""Exercise the actual PixelForge binary over MCP and decode exports with Pillow."""

import argparse
import base64
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import select
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image


PALETTE = [[16, 23, 31], [40, 85, 29], [82, 152, 50], [167, 219, 80], [242, 230, 167]]


class Client:
    def __init__(self, process):
        self.process = process
        self.request_id = 0
        initialized = self.request("initialize", {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "pixelforge-smoke", "version": "1"},
        })
        assert initialized["protocolVersion"] == "2025-11-25", initialized
        self.send({"method": "notifications/initialized"})

    def send(self, message):
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.process.stdin.flush()

    def request(self, method, params=None):
        self.request_id += 1
        self.send({"id": self.request_id, "method": method, "params": params or {}})
        ready, _, _ = select.select([self.process.stdout], [], [], 45)
        assert ready, f"no reply for {method}"
        response = json.loads(self.process.stdout.readline())
        assert response.get("id") == self.request_id and "error" not in response, response
        return response["result"]

    def call(self, name, args=None, error=None):
        result = self.request("tools/call", {"name": name, "arguments": args or {}})
        payload = result["structuredContent"]
        assert result.get("isError", False) == (error is not None), result
        if error:
            assert payload["code"] == error, payload
        images = [base64.b64decode(c["data"]) for c in result["content"] if c["type"] == "image"]
        return payload, images


@contextmanager
def connect(args, root, model=True):
    command = [args.binary, "--root", root, "mcp"]
    if model:
        command.extend(["--model-dir", args.model_dir, "--ort-library", args.ort_library])
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        yield Client(process)
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=35)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
        finally:
            process.stdout.close()
    assert process.returncode == 0, process.returncode


def verify_indexed(image):
    assert image.mode == "P"
    assert image.info["transparency"] == 0
    assert image.getpalette()[3:3 + len(PALETTE) * 3] == [v for rgb in PALETTE for v in rgb]
    assert max(image.get_flattened_data()) <= len(PALETTE)
    assert set(image.convert("RGBA").getchannel("A").get_flattened_data()) <= {0, 255}


def verify(args, root):
    with connect(args, root) as client:
        tools = client.request("tools/list")["tools"]
        assert len(tools) == 9 and all(tool["inputSchema"]["type"] == "object" for tool in tools)
        assert client.call("project_status")[0]["revision"] == 0
        request = {"prompt": "green slime", "seed": 5, "count": 4, "palette": PALETTE}
        first, [preview] = client.call("generate_candidates", request)
        second, [repeat] = client.call("generate_candidates", request)
        assert preview == repeat and first["count"] == 4
        assert client.call("project_status")[0]["sprite"] is None
        image = Image.open(BytesIO(preview))
        assert image.size == (420, 96)
        verify_indexed(image)
        native = image.crop((108, 0, 204, 96)).resize((16, 16), Image.Resampling.NEAREST)
        assert set(native.get_flattened_data()) > {0}
        assert native.getbbox()

        client.call("select_candidate", {"expected_revision": 0, "generation_id": first["generation_id"], "index": 1}, error="invalid")
        selected, _ = client.call("select_candidate", {
            "expected_revision": 0, "generation_id": second["generation_id"], "index": 1,
        })
        assert selected["sprite"]["provenance"]["seed"] == 6
        assert selected["sprite"]["provenance"]["provider"] == "CPUExecutionProvider"
        duplicate = {"op": "duplicate_frame", "frame": 0, "duration_ms": 180}
        write = {"op": "run", "frame": 1, "layer": 0, "x": 0, "y": 0, "indices": [5, 2]}
        client.call("edit_sprite", {"expected_revision": 1, "operations": [duplicate, {**write, "indices": [255]}]}, error="invalid")
        assert client.call("project_status")[0]["sprite"]["durations_ms"] == [100]
        client.call("edit_sprite", {"expected_revision": 1, "operations": [duplicate, write]})
        client.call("edit_history", {"expected_revision": 1, "redo": False}, error="conflict")
        client.call("edit_history", {"expected_revision": 2, "redo": False})
        client.call("edit_history", {"expected_revision": 3, "redo": True})
        assert client.call("validate_sprite")[0] == {"valid": True, "frames": 2, "revision": 4}

    with connect(args, root, model=False) as client:
        assert client.call("project_status")[0]["revision"] == 4
        _, [preview] = client.call("preview_sprite", {"frame": 1, "scale": 2})
        image = Image.open(BytesIO(preview))
        assert image.size == (32, 32)
        assert [image.getpixel((x, 0)) for x in range(4)] == [5, 5, 2, 2]
        client.call("export_sprite", {"expected_revision": 4, "name": "slime", "columns": 2})

    bundle = root / "export-slime"
    with Image.open(bundle / "sprite.png") as sprite, Image.open(bundle / "sheet.png") as sheet:
        verify_indexed(sprite)
        verify_indexed(sheet)
        assert sprite.size == (16, 16) and sheet.size == (32, 16)
        assert sprite.tobytes() == native.tobytes() == sheet.crop((0, 0, 16, 16)).tobytes()
        expected = bytearray(native.tobytes())
        expected[:2] = bytes([5, 2])
        assert sheet.crop((16, 0, 32, 16)).tobytes() == expected
    atlas = json.loads((bundle / "atlas.json").read_text())
    assert atlas["frames"] == [
        {"x": 0, "y": 0, "w": 16, "h": 16, "duration_ms": 100},
        {"x": 16, "y": 0, "w": 16, "h": 16, "duration_ms": 180},
    ]
    print("MCP generation, preview, selection, rollback, undo/redo, reopen and indexed export passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("ort_library", type=Path)
    with TemporaryDirectory() as directory:
        verify(parser.parse_args(), Path(directory))
