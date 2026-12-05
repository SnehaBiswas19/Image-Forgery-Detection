"""Image forensics: har function ek alag clue nikalta hai."""
import io

import cv2
import numpy as np
from PIL import ExifTags, Image


def error_level_analysis(img, quality=90):
    """Image ko dobara JPEG save karke difference dekhte hain."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = np.asarray(Image.open(buf), dtype=np.int16)
    diff = np.abs(np.asarray(img, dtype=np.int16) - resaved)
    scale = 255.0 / max(int(diff.max()), 1)
    return (diff * scale).astype(np.uint8)


def noise_map(img):
    """Median filter hata kar bacha hua noise. Alag noise = shayad alag source."""
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3)).astype(np.float32)
    local = cv2.blur(residual, (16, 16))
    norm = cv2.normalize(local, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def copy_move(img, min_shift=40, min_matches=10):
    """SIFT features se same image ke andar copy-paste hue hisse dhoondhta hai."""
    rgb = np.array(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kp, des = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01).detectAndCompute(gray, None)
    if des is None or len(kp) < 3:
        return rgb, 0

    # Har feature ke 3 nearest neighbours (pehla khud wahi feature hota hai)
    pairs = {}
    for group in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des, k=3):
        if len(group) < 3:
            continue
        _, best, second = group
        a, b = kp[best.queryIdx].pt, kp[best.trainIdx].pt
        far = np.hypot(a[0] - b[0], a[1] - b[1]) >= min_shift
        if far and best.distance < 0.6 * second.distance:
            if a > b:
                a, b = b, a
            pairs[(a, b)] = (a, b)
    if len(pairs) < min_matches:
        return rgb, 0

    src = np.float32([p[0] for p in pairs.values()])
    dst = np.float32([p[1] for p in pairs.values()])

    # RANSAC: sirf wahi matches rakho jo ek hi geometric transform follow karte hain
    cv2.setRNGSeed(0)
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if mask is None or int(mask.sum()) < min_matches:
        return rgb, 0

    good = mask.ravel().astype(bool)
    for a, b in zip(src[good], dst[good]):
        p1, p2 = tuple(map(int, a)), tuple(map(int, b))
        cv2.line(rgb, p1, p2, (255, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(rgb, p1, 4, (0, 255, 0), 1)
        cv2.circle(rgb, p2, 4, (255, 255, 0), 1)
    return rgb, int(good.sum())


def metadata(img):
    """EXIF padhta hai aur editing software ka naam check karta hai."""
    info = {str(ExifTags.TAGS.get(k, k)): str(v)[:100] for k, v in img.getexif().items()}
    software = info.get("Software", "").lower()
    editors = ("photoshop", "gimp", "canva", "snapseed", "lightroom", "picsart")
    return info, any(e in software for e in editors)


def analyse(original):
    info, edited_tag = metadata(original)
    img = original.convert("RGB")
    img.thumbnail((1200, 1200))
    matched, count = copy_move(img)

    reasons = []
    if count:
        reasons.append(f"Copy-move: {count} matching feature pairs follow the same transform.")
    if edited_tag:
        reasons.append(f"Metadata names editing software: {info['Software']}.")

    if count:
        verdict, level = "Suspicious: signs of copy-move forgery", "bad"
    elif edited_tag:
        verdict, level = "Saved with editing software", "warn"
    else:
        verdict, level = "No strong automatic evidence found", "ok"
        reasons.append("This does not prove the image is authentic. Review the ELA and noise views.")

    # Heuristic score (probability nahi): 0 matches = 0, 10 = 50, zyada matches = 100 ke kareeb
    score = round(100 * count / (count + 10))
    prediction = "Forgery suspected" if count else "No copy-move detected"

    return {
        "prediction": prediction, "score": score,
        "verdict": verdict, "level": level, "reasons": reasons, "metadata": info,
        "matches": count, "edited_tag": edited_tag, "size": f"{img.width} x {img.height}",
        "images": {
            "Original": np.asarray(img),
            "Copy-Move": matched,
            "Error Level": error_level_analysis(img),
            "Noise Map": noise_map(img),
        },
    }
