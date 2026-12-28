"""Loopback HTTP server and web interface."""

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError

from .config import state_directory
from .embeddings import EMBEDDING_MODELS
from .workflow import Assistant


def serve(port, model, *, openai_model=None, embedding_model=None):
    runtime = state_directory()
    assistant = Assistant(vector_directory=runtime / ".embedding-cache", model=model,
                          openai_model=openai_model, embedding_model=embedding_model)
    page = (Path(__file__).resolve().parent / "web" / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload, content_type="application/json"):
            body = json.dumps(payload).encode() if content_type == "application/json" else payload
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, page, "text/html; charset=utf-8")
            elif self.path == "/health":
                info = {"status": "ok", "chunks": len(assistant.chunks),
                        "answer_mode": assistant.answer_mode, "model": assistant.model,
                        "embedding_model": assistant.embedding_model, "vector_store": assistant.vector_store}
                info["corpus"] = assistant.manifest
                info["retrieval_modes"] = assistant.modes
                self.reply(200, info)
            elif self.path == "/api/sources":
                self.reply(200, [chunk.citation() for chunk in assistant.chunks])
            else:
                self.reply(404, {"error": "Unknown route."})

        def do_POST(self):
            if self.path != "/api/ask":
                self.reply(404, {"error": "Unknown route."})
                return
            if (openai_model or embedding_model) and self.headers.get_content_type() != "application/json":
                self.reply(415, {"error": "OpenAI requests require an application/json body."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 8192:
                    raise ValueError("Invalid request size.")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict) or not isinstance(request.get("question"), str):
                    raise ValueError("A question string is required.")
            except (ValueError, UnicodeError):
                self.reply(400, {"error": "Send a valid JSON question."})
                return
            mode = request.get("mode", "hybrid")
            if mode not in assistant.modes or not 1 <= len(request["question"].strip()) <= 800:
                self.reply(400, {"error": "Enter a question of up to 800 characters and a valid mode."})
                return
            try:
                self.reply(200, assistant.ask(request["question"], mode, trace_path=runtime / "traces.jsonl"))
            except (URLError, TimeoutError, ValueError, KeyError, AttributeError, RuntimeError):
                logging.exception("Retrieval or answer generation failed")
                self.reply(502, {"error": "Retrieval or answer generation did not complete."})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        title = assistant.manifest["title"]
        print(f"{title} is running at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    providers = parser.add_mutually_exclusive_group()
    providers.add_argument("--model", help="Optional model already installed in local Ollama")
    providers.add_argument("--openai-model", help="OpenAI model that supports Structured Outputs")
    parser.add_argument("--embedding-model", choices=EMBEDDING_MODELS,
                        help="Use OpenAI embeddings in the local LanceDB vector store")
    args = parser.parse_args()
    try:
        serve(args.port, args.model, openai_model=args.openai_model,
              embedding_model=args.embedding_model)
    except ValueError as error:
        parser.error(str(error))
