#!/usr/bin/env python3
"""Stdlib-only self-test & automated debugging loop for paged_proxy v3."""
import argparse
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class MockLlamaState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.page_prompts: list[str] = []
        self.agent_payloads: list[dict[str, Any]] = []
        self.slot_actions: list[str] = []
        self.scan_round = 0


def make_mock_handler(state: MockLlamaState) -> type[http.server.BaseHTTPRequestHandler]:
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            if self.path.startswith("/slots"):
                with state.lock:
                    state.slot_actions.append(self.path)
                self._send_json(200, {"ok": True})
                return

            req: dict[str, Any] = json.loads(raw)
            msgs: list[dict[str, Any]] = req.get("messages", [])
            last_txt = str(msgs[-1].get("content", "")) if msgs else ""

            if "=== PAGE [" in last_txt:
                with state.lock:
                    state.page_prompts.append(last_txt)
                assert "Location: Page " in last_txt, "Missing tail Location marker"
                ans = "func TARGET_SYMBOL() { return 42 }" if "TARGET_SYMBOL" in last_txt else "NONE"
                self._send_json(200, {"choices": [{"message": {"role": "assistant", "content": ans}}]})
                return

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                temp = float(req.get("temperature", 0.0) or 0.0)
                if temp < 0.8:
                    loop_txt = "<think>repeating the exact same wrong hypothesis now.\n" * 4
                    for chunk_txt in [loop_txt[:80], loop_txt[80:]]:
                        ev = {"choices": [{"delta": {"content": chunk_txt}}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                else:
                    for part in ["Pivoted cleanly.</think>", " FINAL_RECOVERED"]:
                        ev = {"choices": [{"delta": {"content": part}}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            with state.lock:
                state.agent_payloads.append(req)
                tools: list[dict[str, Any]] = req.get("tools", [])
                tool_names = [t.get("function", {}).get("name") for t in tools]
                if (
                    "paged_scan_file" in tool_names
                    and state.scan_round == 0
                    and any("trigger_virtual_scan" in str(m.get("content", "")) for m in msgs)
                ):
                    state.scan_round += 1
                    scan_target = os.environ.get("HARNESS_SCAN_FILE", "")
                    tc = [{
                        "id": "call_scan_1",
                        "type": "function",
                        "function": {
                            "name": "paged_scan_file",
                            "arguments": json.dumps({"file_path": scan_target, "query": "TARGET_SYMBOL"}),
                        },
                    }]
                    self._send_json(200, {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": tc}}]})
                    return

            self._send_json(200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": f"ECHO_OK{len(msgs)}"}}]})

    return MockHandler


def http_req(
    url: str,
    method: str = "GET",
    payload: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def run_suite(proxy_dir: str, binary_path: str) -> None:
    state = MockLlamaState()
    mock_port = free_port()
    proxy_port = free_port()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", mock_port), make_mock_handler(state))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    with tempfile.TemporaryDirectory() as tmp:
        scan_file = os.path.join(tmp, "big_source.go")
        with open(scan_file, "w", encoding="utf-8") as f:
            f.write(("package demo\n// padding line\n" * 60) + "func TARGET_SYMBOL() int { return 42 }\n")
        os.environ["HARNESS_SCAN_FILE"] = scan_file

        cfg_path = os.path.join(tmp, "paged_proxy.json")
        with open(os.path.join(proxy_dir, "paged_proxy.json"), "r", encoding="utf-8") as f:
            cfg: dict[str, Any] = json.load(f)
        cfg["listen"] = f":{proxy_port}"
        cfg["backend"] = f"http://127.0.0.1:{mock_port}"
        cfg["page_chars"] = 500
        cfg["overlap_chars"] = 60
        cfg["agent_mode"]["sliding_window_char_budget"] = 2200
        cfg["agent_mode"]["tool_output_max_chars"] = 400
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        proc = subprocess.Popen(
            [binary_path, "--config", cfg_path, "--listen", f":{proxy_port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        base = f"http://127.0.0.1:{proxy_port}"
        try:
            for _ in range(40):
                try:
                    code, _ = http_req(base + "/health")
                    if code == 200:
                        break
                except Exception:
                    time.sleep(0.1)
            else:
                raise RuntimeError("paged_proxy did not become healthy")

            # 1. Dashboard & Coffee footer check
            _, html = http_req(base + "/")
            assert "Turtle Me a Coffee" in html, "Missing support footer in dashboard.html"
            _, st_raw = http_req(base + "/v1/status")
            st: dict[str, Any] = json.loads(st_raw)
            assert st["support_url"] == "https://resouler.github.io", "Unexpected support_url"

            # 2. Metadata short-circuit check
            _, meta_raw = http_req(base + "/v1/chat/completions", "POST", {
                "model": "bonsai",
                "messages": [{"role": "user", "content": "Create a concise, 3-5 word title for this chat."}],
            })
            assert "Coding Session" in meta_raw, "Metadata short-circuit failed"

            # 3. Map-reduce Build #5 preservation check
            big_doc = ("filler line\n" * 60) + "func TARGET_SYMBOL() { return 42 }\n" + ("tail\n" * 20)
            _, mr_raw = http_req(base + "/v1/chat/completions", "POST", {
                "model": "bonsai",
                "messages": [{"role": "user", "content": big_doc + "\n\nExtract TARGET_SYMBOL"}],
            })
            assert "TARGET_SYMBOL" in mr_raw, f"map_reduce extract missing {mr_raw}"
            assert len(state.page_prompts) >= 1, "Stage-1 page sweep did not execute"

            # 4. Agent mode virtual paged_scan_file interception + sliding-window compaction
            msgs: list[dict[str, Any]] = [{"role": "system", "content": "You are a coding agent."}]
            for i in range(15):
                msgs.append({"role": "user", "content": f"Step {i} trigger_virtual_scan" if i == 14 else f"Turn {i}"})
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "foo.go"}'}}]})
                msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": ("func Alpha() {}\n" * 60)})
            _, ag_raw = http_req(base + "/v1/chat/completions", "POST", {
                "model": "bonsai",
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                "messages": msgs,
            })
            assert "ECHO_OK" in ag_raw, f"Agent response failed {ag_raw}"
            last_req = state.agent_payloads[-1]
            post_sys_chars = sum(len(str(m.get("content", ""))) for m in last_req["messages"] if m.get("role") != "system")
            assert post_sys_chars <= 2400, f"Sliding window exceeded budget {post_sys_chars}"

            # 5. Streaming Pinball Nudge loop-breaker check
            _, sse_raw = http_req(base + "/v1/chat/completions", "POST", {
                "model": "bonsai",
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "Debug loop"}],
            })
            assert "Wait—step back" in sse_raw and "FINAL_RECOVERED" in sse_raw, f"Pinball Nudge failed {sse_raw}"

            # 6. Pages & Config endpoints
            _, pages_raw = http_req(base + "/v1/pages")
            pages_obj: dict[str, Any] = json.loads(pages_raw)
            assert (pages_obj["virtual_pages_count"] if "virtual_pages_count" in pages_obj else len(pages_obj["pages"])) >= 1
            _, final_st_raw = http_req(base + "/v1/status")
            final_st: dict[str, Any] = json.loads(final_st_raw)
            assert final_st["nudge_events_triggered"] >= 1, "Nudge counter did not increment"
            print("[harness] ALL 6 CHECKS PASSED", json.dumps({
                "map_reduce_reqs": final_st["requests_map_reduce"],
                "agent_reqs": final_st["requests_agent"],
                "nudges": final_st["nudge_events_triggered"],
                "virtual_pages": final_st["virtual_pages_count"],
            }))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="paged_proxy v3 self-test & debugging loop")
    parser.add_argument("--dir", default=".", help="Directory containing Go sources")
    parser.add_argument("--binary", default="", help="Prebuilt paged_proxy binary path")
    parser.add_argument("--loop", type=int, default=1, help="Max automated debug/retry iterations")
    args = parser.parse_args()

    proxy_dir = os.path.abspath(args.dir)
    binary = args.binary
    built_tmp: str | None = None

    for attempt in range(1, args.loop + 1):
        try:
            if not binary:
                built_tmp = tempfile.mkdtemp(prefix="paged_proxy_bin_")
                ext = ".exe" if os.name == "nt" else ""
                binary = os.path.join(built_tmp, "paged_proxy" + ext)
                print(f"[harness] Building Go binary in {proxy_dir}...")
                subprocess.run(["go", "build", "-o", binary, "."], cwd=proxy_dir, check=True)
                subprocess.run([binary, "--self-test"], cwd=proxy_dir, check=True)

            run_suite(proxy_dir, binary)
            sys.exit(0)
        except Exception as exc:
            print(f"[harness] Attempt {attempt}/{args.loop} failed: {exc}", file=sys.stderr)
            if attempt == args.loop:
                sys.exit(1)
            time.sleep(1)
        finally:
            if built_tmp and os.path.isdir(built_tmp):
                shutil.rmtree(built_tmp, ignore_errors=True)
                binary = args.binary


if __name__ == "__main__":
    main()
