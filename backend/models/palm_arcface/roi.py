# auto-generated from notebook — do not edit by hand
import math, numpy as np, cv2
SMALL_W, OUT_SIZE = 400, 224
PALM_SCALE, BAND_TOP, FOREARM_TRIM = 1.15, 0.42, 0.04
MAX_BG_FRAC = 0.35
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _rotate_expand(img, center, deg, flags=cv2.INTER_NEAREST):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(center, deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nW / 2 - center[0]
    M[1, 2] += nH / 2 - center[1]
    return cv2.warpAffine(img, M, (nW, nH), flags=flags, borderValue=0), M


def hand_mask(small_gray):
    blur = cv2.GaussianBlur(small_gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,  k, iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    cnt = max(cnts, key=cv2.contourArea)
    mask = np.zeros_like(bw)
    cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
    return mask, cnt


def wrist_anchor(mask):
    """
    Wrist = where the arm leaves the frame. Use the single image edge with the
    most mask contact; its contact centroid is the wrist entry point.
    Returns ((x, y), contact_fraction) or (None, 0.0).
    """
    b = mask > 0
    H, W = b.shape
    edges = {
        'top':    (np.flatnonzero(b[0]),     lambda i: (i, 0.0)),
        'bottom': (np.flatnonzero(b[-1]),    lambda i: (i, H - 1.0)),
        'left':   (np.flatnonzero(b[:, 0]),  lambda i: (0.0, i)),
        'right':  (np.flatnonzero(b[:, -1]), lambda i: (W - 1.0, i)),
    }
    name = max(edges, key=lambda e: edges[e][0].size)
    idx, to_xy = edges[name]
    if idx.size == 0:
        return None, 0.0
    denom = W if name in ('top', 'bottom') else H
    return to_xy(float(idx.mean())), idx.size / denom


def palm_center_dt(mask_rot, wrist_at_bottom):
    """
    Largest inscribed circle, restricted to the wrist half of the hand.
    Returns (row, col, radius) in the rotated frame.
    """
    m = mask_rot > 0
    rows = np.flatnonzero(m.any(axis=1))
    if rows.size < 20:
        return None
    a0, a1 = int(rows[0]), int(rows[-1])
    span = a1 - a0

    dt = cv2.distanceTransform(mask_rot, cv2.DIST_L2, 5)

    band = np.zeros_like(dt, dtype=bool)
    if wrist_at_bottom:
        lo = a0 + int(BAND_TOP * span)
        hi = a1 - int(FOREARM_TRIM * span)
    else:
        lo = a0 + int(FOREARM_TRIM * span)
        hi = a1 - int(BAND_TOP * span)
    lo, hi = max(a0, lo), min(a1, hi)
    if hi - lo < 5:
        lo, hi = a0, a1
    band[lo:hi + 1, :] = True

    dts = np.where(band, dt, 0.0)
    r, c = np.unravel_index(int(np.argmax(dts)), dts.shape)
    rad = float(dts[r, c])
    if rad < 3:
        return None
    return int(r), int(c), rad


def palm_roi(path, return_debug=False):
    full = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if full is None:
        return None
    H, W = full.shape
    s = SMALL_W / W
    small = cv2.resize(full, (SMALL_W, int(H * s)), interpolation=cv2.INTER_AREA)

    mask, cnt = hand_mask(small)
    if mask is None:
        return None

    anchor, contact = wrist_anchor(mask)

    # rotation: minAreaRect major axis -> vertical
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    e0, e1 = box[1] - box[0], box[2] - box[1]
    major = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    phi0 = math.degrees(math.atan2(major[1], major[0])) - 90.0

    mom = cv2.moments(mask, binaryImage=True)
    if mom['m00'] == 0:
        return None
    ctr = (mom['m10'] / mom['m00'], mom['m01'] / mom['m00'])

    mask_rot, M_rot = _rotate_expand(mask, ctr, phi0)

    # direction: put the wrist at the bottom
    if anchor is not None:
        aw = M_rot @ np.array([anchor[0], anchor[1], 1.0])
        rr = np.flatnonzero((mask_rot > 0).any(axis=1))
        wrist_at_bottom = aw[1] > 0.5 * (rr[0] + rr[-1])
        oriented = True
    else:
        wrist_at_bottom, oriented = True, False   # unverified guess

    if not wrist_at_bottom:
        mask_rot, M_rot = _rotate_expand(mask, ctr, phi0 + 180.0)
        phi0 += 180.0
        wrist_at_bottom = True

    geo = palm_center_dt(mask_rot, wrist_at_bottom)
    if geo is None:
        return None
    pr, pc, rad = geo

    inv = cv2.invertAffineTransform(M_rot)
    p = inv @ np.array([pc, pr, 1.0])
    cx, cy = p[0] / s, p[1] / s
    side   = (PALM_SCALE * 2.0 * rad) / s

    M = cv2.getRotationMatrix2D((float(cx), float(cy)), phi0, OUT_SIZE / side)
    M[0, 2] += OUT_SIZE / 2 - cx
    M[1, 2] += OUT_SIZE / 2 - cy

    crop = cv2.warpAffine(full, M, (OUT_SIZE, OUT_SIZE),
                          flags=cv2.INTER_AREA, borderValue=255)
    mask_full = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    mcrop = cv2.warpAffine(mask_full, M, (OUT_SIZE, OUT_SIZE), flags=cv2.INTER_NEAREST)

    bg = float((mcrop == 0).mean())
    crop = CLAHE.apply(crop)
    crop[mcrop == 0] = 0

    info = dict(bg_frac=bg, radius=rad, side_px=float(side),
                contact=float(contact), oriented=bool(oriented),
                ok=bool(bg <= MAX_BG_FRAC and oriented))
    if return_debug:
        corners = cv2.invertAffineTransform(M) @ np.array(
            [[0, OUT_SIZE, OUT_SIZE, 0], [0, 0, OUT_SIZE, OUT_SIZE], [1, 1, 1, 1]])
        info.update(corners=corners.T, small=small, scale=s,
                    circle=(cx * s, cy * s, rad))
    return crop, info
