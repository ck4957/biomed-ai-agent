"""Lightweight, single-threaded OpenAI-compatible HTTP server for local Qwen models via Apple Silicon MLX.

Runs MLX Metal GPU generation on the main thread (avoiding the `mlx_lm.server` worker-thread
Metal stream bug) and parses Qwen `<tool_call>...</tool_call>` emissions into standard OpenAI
`tool_calls` payloads.

Usage:
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 src/biomed_agent/local_server.py \
        --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8090
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import mlx_lm
from mlx_lm.sample_utils import make_sampler

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _normalize_messages_for_qwen(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI-format messages (including tool_calls with JSON-string args) for Qwen's Jinja template."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        if m.get("tool_calls"):
            fixed_calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function", {}))
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                fn["arguments"] = args
                fixed_calls.append({"type": "function", "function": fn})
            m["tool_calls"] = fixed_calls
        normalized.append(m)
    return normalized


def _extract_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract `<tool_call>{...}</tool_call>` blocks into OpenAI-compatible `tool_calls`."""
    tool_calls: list[dict[str, Any]] = []
    for raw_json in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw_json)
            name = obj.get("name")
            arguments = obj.get("arguments", {})
            if isinstance(name, str):
                args_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
        except Exception:
            continue
    cleaned = TOOL_CALL_RE.sub("", text).strip()
    return cleaned, tool_calls


class LocalQwenHTTPServer(HTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], model_id: str) -> None:
        super().__init__(server_address, LocalQwenHandler)
        self.model_id = model_id
        print(f"Loading local Qwen MLX model: {model_id} ...", flush=True)
        self.model, self.tokenizer = mlx_lm.load(model_id)
        print(f"Loaded {model_id}. Listening on http://{server_address[0]}:{server_address[1]}/v1", flush=True)


class LocalQwenHandler(BaseHTTPRequestHandler):
    server: LocalQwenHTTPServer

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.model_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "local-mlx",
                        }
                    ],
                },
            )
            return
        self._send_json(404, {"error": f"Not found: {self.path}"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": f"Not found: {self.path}"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        messages = _normalize_messages_for_qwen(body.get("messages", []))
        tools = body.get("tools") or None
        temperature = float(body.get("temperature", 0.0))
        max_tokens = int(body.get("max_tokens", 2048))

        prompt = self.server.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        sampler = make_sampler(temp=temperature)
        raw_output = mlx_lm.generate(
            self.server.model,
            self.server.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        )

        content, tool_calls = _extract_qwen_tool_calls(raw_output)
        message: dict[str, Any] = {"role": "assistant", "content": content}
        finish_reason = "stop"
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish_reason = "tool_calls"

        self._send_json(
            200,
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.server.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Qwen MLX OpenAI-compatible server")
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen3-4B-Instruct-2507-4bit",
        help="Local MLX Qwen model ID or path",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    httpd = LocalQwenHTTPServer((args.host, args.port), model_id=args.model)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
