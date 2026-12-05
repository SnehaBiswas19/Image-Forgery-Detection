import io
from pathlib import Path

from PIL import Image

from app import app
from forensics import analyse

root = Path(__file__).parent / "samples"
assert analyse(Image.open(root / "original.png"))["level"] == "ok"
assert analyse(Image.open(root / "forged.png"))["level"] == "bad"

client = app.test_client()
assert client.get("/").status_code == 200
data = {"image": (io.BytesIO((root / "forged.png").read_bytes()), "forged.png")}
assert b"copy-move" in client.post("/", data=data).data
bad = {"image": (io.BytesIO(b"not an image"), "x.png")}
assert b"not a valid image" in client.post("/", data=bad).data
assert b"copy-move" in client.post("/", data={"sample": "forged"}).data
assert analyse(Image.open(root / "original.png"))["score"] == 0
assert analyse(Image.open(root / "forged.png"))["score"] > 50
assert client.get("/samples/forged").status_code == 200
print("All tests passed")
