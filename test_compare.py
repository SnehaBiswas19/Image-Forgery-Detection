import io
from pathlib import Path

from PIL import Image, ImageDraw

from app import app
from compare import compare

root = Path(__file__).parent / "samples"
original = Image.open(root / "original.png").convert("RGB")
edited = original.copy()
ImageDraw.Draw(edited).ellipse((60, 250, 170, 340), fill=(20, 90, 200))  # naya object joda


def whatsapp(img):  # chhota size + JPEG compression
    buf = io.BytesIO()
    img.resize((480, 320)).save(buf, "JPEG", quality=70)
    return Image.open(buf)


cases = {
    "same image": (original, "ok"),
    "original, resized + JPEG": (whatsapp(original), "ok"),
    "original, cropped": (original.crop((30, 20, 570, 390)), "ok"),
    "added object": (edited, "bad"),
    "added object, resized + JPEG": (whatsapp(edited), "bad"),
    "added object, cropped": (edited.crop((20, 20, 570, 390)), "bad"),
    "copy-move forged": (Image.open(root / "forged.png"), "bad"),
    "unrelated image": (Image.effect_noise((600, 400), 80), "warn"),
}
failed = []
for name, (image, expected) in cases.items():
    got = compare(original, image)
    print(f"{name:32} {got['level']:5} {got['changed']}")
    if got["level"] != expected:
        failed.append(name)
assert not failed, failed

client = app.test_client()
page = client.post("/", data={"sample": "forged", "reference_sample": "original"}).data
assert b"Comparison with Original" in page and b"Modified" in page
buf = io.BytesIO()
edited.save(buf, "PNG")
raw = (root / "original.png").read_bytes()
page = client.post("/", data={"image": (io.BytesIO(buf.getvalue()), "e.png"),
                              "reference": (io.BytesIO(raw), "o.png")}).data
assert b"Modified" in page
bad = client.post("/", data={"sample": "forged", "reference": (io.BytesIO(b"x"), "o.png")}).data
assert b"not a valid image" in bad
print("Comparison tests passed")
