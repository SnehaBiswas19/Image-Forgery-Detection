import base64
import io
import time
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory
from PIL import Image

from compare import compare
from forensics import analyse

app = Flask(__name__)
SAMPLES = Path(__file__).parent / "samples"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


def to_data_url(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    if request.method == "POST":
        file = request.files.get("image")
        sample = request.form.get("sample")
        if sample in ("original", "forged"):
            source, name = SAMPLES / f"{sample}.png", f"{sample}.png (demo sample)"
        elif file and file.filename:
            source, name = file.stream, file.filename
        else:
            source, name = None, None
            error = "Please choose an image first."
        if source:
            try:
                started = time.perf_counter()
                result = analyse(Image.open(source))
                reference = request.files.get("reference")
                if request.form.get("reference_sample") == "original":
                    reference = SAMPLES / "original.png"
                elif reference and reference.filename:
                    reference = reference.stream
                else:
                    reference = None
                if reference:
                    if hasattr(source, "seek"):
                        source.seek(0)
                    result["compare"] = compare(Image.open(reference), Image.open(source))
                    if result["compare"]["image"] is not None:
                        result["compare"]["image"] = to_data_url(result["compare"]["image"])
                result["seconds"] = f"{time.perf_counter() - started:.2f}"
                result["images"] = {k: to_data_url(v) for k, v in result["images"].items()}
                result["filename"] = name
            except (OSError, ValueError, Image.DecompressionBombError):
                error = "This is not a valid image. Please upload a JPG or PNG."
    return render_template("index.html", result=result, error=error)


@app.route("/samples/<any(original, forged):name>")
def sample_image(name):
    return send_from_directory(SAMPLES, f"{name}.png")


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", result=None, error="The file is larger than 10 MB."), 413


if __name__ == "__main__":
    app.run(debug=False, port=5050)
