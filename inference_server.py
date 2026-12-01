"""Serve live predictions for the local photo gallery."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from cat import CLASSES, classify, load_classifier, torch


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    data = root / "data"
    photos = {
        path.relative_to(data).as_posix(): path
        for split in ("train", "val", "test")
        for label in CLASSES
        for path in (data / split / label).glob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file()
    }
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_classifier(root / "cat.pt", device)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/api/check":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 512:
                    return self.send_error(400)
                photo = photos.get(self.rfile.read(size).decode())
            except ValueError:
                return self.send_error(400)
            if photo is None:
                return self.send_error(404)
            try:
                label, score = classify(model, photo, device)
            except (OSError, RuntimeError):
                return self.send_error(500, "Prediction failed")
            body = json.dumps({"label": label, "score": score}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
