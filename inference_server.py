"""Serve live predictions and prepare uploads entirely in memory."""
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image, ImageOps
from cat import CLASSES, WEIGHTS, classify_tensor, load_classifier, load_image, torch
from identity_runtime import identify, load_identity_model


MAX_UPLOAD = 10 * 1024 * 1024
TENSOR_SHAPE = (3, 224, 224)
TENSOR_BYTES = 3 * 224 * 224 * 4


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        prepare = self.path == "/api/prepare"
        if not prepare and self.path != "/api/check":
            return self.send_error(404)
        binary = self.headers.get_content_type() == "application/octet-stream"
        limit = MAX_UPLOAD if prepare else TENSOR_BYTES if binary else 512
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > limit:
                return self.send_error(413)
            if size <= 0 or (binary and not prepare and size != TENSOR_BYTES):
                return self.send_error(400)
            body = self.rfile.read(size)
            if len(body) != size:
                return self.send_error(400)
            if prepare:
                with Image.open(io.BytesIO(body), formats=("JPEG", "PNG", "WEBP")) as image:
                    if image.width * image.height > 24_000_000:
                        return self.send_error(413)
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    tensor = WEIGHTS.transforms()(rgb)
                return self.reply(tensor.numpy().astype("<f4", copy=False).tobytes(),
                                  "application/octet-stream")
            if binary:
                tensor = torch.frombuffer(bytearray(body), dtype=torch.float32).reshape(TENSOR_SHAPE)
                if not torch.isfinite(tensor).all() or tensor.abs().max() > 3:
                    return self.send_error(400)
            else:
                photo = photos.get(body.decode())
                if photo is None:
                    return self.send_error(404)
                tensor = WEIGHTS.transforms()(load_image(photo))
            label, score = classify_tensor(model, tensor, device)
            match = identify(encoder, gallery, tensor, device)
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            return self.send_error(400, "Could not read photo")
        except RuntimeError:
            return self.send_error(500, "Prediction failed")
        self.reply(json.dumps({"label": label, "score": score, "embedding": match}).encode(), "application/json")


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
    for path in (data / "identity_pilot/test/known").glob("*/*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            photos[path.relative_to(data).as_posix()] = path
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_classifier(root / "cat.pt", device)
    encoder, gallery = load_identity_model(model, root / "cat.pt", root / "identity-b.pt", device)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
