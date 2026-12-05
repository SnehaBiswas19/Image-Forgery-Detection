"""Original (reference) aur suspect image ka seedha comparison."""
import cv2
import numpy as np
from PIL import ImageOps


def _load(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1200, 1200))
    return np.array(img)


def _align(ref, sus):
    """Crop ya rotate hui suspect image ko reference par set karta hai."""
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(sus, cv2.COLOR_RGB2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), None)
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return None
    good = [p[0] for p in cv2.BFMatcher().knnMatch(d1, d2, k=2)
            if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
    if len(good) < 15:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3)
    if matrix is None or int(mask.sum()) < 15:
        return None
    size = (ref.shape[1], ref.shape[0])
    warped = cv2.warpPerspective(sus, matrix, size)
    valid = cv2.warpPerspective(np.full(sus.shape[:2], 255, np.uint8), matrix, size)
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    return warped, valid


def _difference(ref, sus, valid):
    a = cv2.GaussianBlur(ref, (5, 5), 0)  # blur se JPEG ka halka noise ignore hota hai
    b = cv2.GaussianBlur(sus, (5, 5), 0)
    mask = ((cv2.absdiff(a, b).max(axis=2) > 30) & (valid > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = max(60, int(0.0003 * mask.size))
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in keep]
    fraction = float(np.isin(labels, keep).sum()) / max(int((valid > 0).sum()), 1)
    return boxes, fraction


def compare(reference, suspect):
    ref, sus = _load(reference), _load(suspect)
    ratio_ref = ref.shape[1] / ref.shape[0]
    ratio_sus = sus.shape[1] / sus.shape[0]
    aligned = None
    if abs(ratio_ref - ratio_sus) / ratio_ref < 0.01:
        # Same shape: badi image ko chhoti ke size par le aao
        if ref.size > sus.size:
            ref = cv2.resize(ref, (sus.shape[1], sus.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            sus = cv2.resize(sus, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        valid = np.full(ref.shape[:2], 255, np.uint8)
        boxes, fraction = _difference(ref, sus, valid)
        aligned = (sus, boxes, fraction, 1.0)
    if aligned is None or aligned[2] > 0.4:
        warped = _align(ref, sus)
        if warped:
            boxes, fraction = _difference(ref, warped[0], warped[1])
            coverage = float((warped[1] > 0).mean())
            if aligned is None or fraction < aligned[2]:
                aligned = (warped[0], boxes, fraction, coverage)

    if aligned is None or aligned[2] > 0.6 or aligned[3] < 0.25:
        return {"level": "warn", "prediction": "Could not compare", "changed": None, "regions": 0,
                "summary": "The two images are too different to compare reliably. Use two versions of the same photo.",
                "image": None}

    shown, boxes, fraction, coverage = aligned
    marked = shown.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(marked, (x, y), (x + w, y + h), (255, 0, 0), 3)
    if boxes:
        level, prediction = "bad", "Modified"
        summary = f"{len(boxes)} region(s) differ from the original. Red boxes show where."
    else:
        level, prediction = "ok", "No visible change"
        summary = "No visible difference from the original was found. Very small or faint edits can be missed."
    if coverage < 0.97:
        summary += " Only the overlapping area was compared, so the image may have been cropped or rotated."
    return {"level": level, "prediction": prediction, "changed": round(fraction * 100, 2),
            "regions": len(boxes), "summary": summary, "image": marked}
