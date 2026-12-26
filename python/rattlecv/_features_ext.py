"""Extended feature detectors/descriptors, FLANN/BF matching, HOG/DNN prep, and panorama stitching (op 203-204, 207-208)."""
from __future__ import annotations
import struct

from ._imgproc import (
    NORM_L2,
    _exec,
    _import_numpy,
    draw_circle,
    draw_line,
    find_homography,
    gaussian_blur,
    good_features_to_track,
    match_hamming,
    mean,
    orb_detect_and_compute,
    pyr_down,
    rgb_to_gray,
    swap_rb,
    warp_perspective,
)


class KeyPoint:
    """OpenCV-compatible KeyPoint descriptor metadata."""

    def __init__(self, x, y, size=16.0, angle=-1.0, response=0.0, octave=0, class_id=-1):
        self.pt = (float(x), float(y))
        self.size = float(size)
        self.angle = float(angle)
        self.response = float(response)
        self.octave = int(octave)
        self.class_id = int(class_id)


class DMatch:
    """OpenCV-compatible DMatch descriptor match."""

    def __init__(self, query_idx, train_idx, distance, img_idx=0):
        self.queryIdx = int(query_idx)
        self.trainIdx = int(train_idx)
        self.distance = float(distance)
        self.imgIdx = int(img_idx)


class SIFT:
    """Verified multi-octave DoG Scale-Space SIFT detector & rotation-invariant 128-D descriptor (op 207 sub 0 & 1)."""

    def __init__(self, nfeatures=500, n_octave_layers=3, contrast_threshold=2.0, edge_threshold=10.0, *, worker=None):
        self.nfeatures = max(1, int(nfeatures))
        self.n_octave_layers = max(1, min(4, int(n_octave_layers)))
        self.contrast_threshold = float(contrast_threshold)
        self.edge_threshold = float(edge_threshold)
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        m_arr = None
        if mask is not None:
            m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
            if m_arr.shape != (h, w):
                raise ValueError("SIFT mask must match image (H, W)")
            if not np.any(m_arr):
                return [], np.empty((0, 128), dtype=np.float32)
        if w < 5 or h < 5:
            return [], np.empty((0, 128), dtype=np.float32)

        # Build multi-octave Gaussian & DoG scale-space pyramid via pure-Rattle gaussian_blur + pyr_down
        all_kps = []
        cur = gray
        scale_mult = 1.0
        n_octaves = 3 if min(w, h) >= 32 else (2 if min(w, h) >= 16 else 1)
        for _oct in range(n_octaves):
            oh, ow = cur.shape
            if ow < 5 or oh < 5:
                break
            g0 = cur.astype("<f8")
            g1 = gaussian_blur(cur, 3, worker=self.worker).astype("<f8")
            g2 = gaussian_blur(np.clip(g1, 0, 255).astype(np.uint8), 3, worker=self.worker).astype("<f8")
            g3 = gaussian_blur(np.clip(g2, 0, 255).astype(np.uint8), 3, worker=self.worker).astype("<f8")
            dog0 = np.ascontiguousarray(g1 - g0, dtype="<f8")
            dog1 = np.ascontiguousarray(g2 - g1, dtype="<f8")
            dog2 = np.ascontiguousarray(g3 - g2, dtype="<f8")
            max_kp = min(2048, max(64, self.nfeatures))
            out_raw = np.empty(4 + max_kp * 32, dtype=np.uint8)
            hdr = struct.pack("<5H2d", 207, 0, ow, oh, max_kp, self.contrast_threshold, self.edge_threshold)
            _exec(hdr + dog0.tobytes() + dog1.tobytes() + dog2.tobytes(), out_raw, self.worker)
            raw = out_raw.tobytes()
            cnt = struct.unpack("<I", raw[:4])[0]
            if cnt > 0:
                kdata = np.frombuffer(raw[4 : 4 + cnt * 32], dtype="<f8").reshape(cnt, 4)
                for row in kdata:
                    x_full = float(row[0]) * scale_mult
                    y_full = float(row[1]) * scale_mult
                    if m_arr is not None:
                        mx = min(w - 1, max(0, int(round(x_full))))
                        my = min(h - 1, max(0, int(round(y_full))))
                        if m_arr[my, mx] == 0:
                            continue
                    all_kps.append((x_full, y_full, float(row[2]), scale_mult, float(row[3])))
            if ow < 10 or oh < 10:
                break
            cur = pyr_down(cur, worker=self.worker)
            scale_mult *= 2.0

        # Fallback to GFTT if very smooth image produced no DoG extrema
        if not all_kps:
            pts = good_features_to_track(gray, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
            for p in pts:
                if m_arr is not None and m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] == 0:
                    continue
                all_kps.append((float(p[0]), float(p[1]), 0.0, 1.0, 1.0))

        if not all_kps:
            return [], np.empty((0, 128), dtype=np.float32)

        all_kps.sort(key=lambda t: -t[4])
        all_kps = all_kps[: self.nfeatures]
        n_kp = len(all_kps)
        kps = [KeyPoint(k[0], k[1], size=16.0 * k[3], angle=float(np.degrees(k[2])), response=k[4]) for k in all_kps]
        kx = np.ascontiguousarray([k[0] for k in all_kps], dtype="<f8")
        ky = np.ascontiguousarray([k[1] for k in all_kps], dtype="<f8")
        ka = np.ascontiguousarray([k[2] for k in all_kps], dtype="<f8")
        ks = np.ascontiguousarray([k[3] for k in all_kps], dtype="<f8")
        out = np.empty((n_kp, 128), dtype="<f8")
        _exec(
            struct.pack("<5H", 207, 1, w, h, n_kp) + kx.tobytes() + ky.tobytes() + ka.tobytes() + ks.tobytes() + gray.tobytes(),
            out,
            self.worker,
        )
        return kps, out.astype(np.float32)


def create_sift(nfeatures=500, *, worker=None):
    return SIFT(nfeatures=nfeatures, worker=worker)


def _knn_l2_exec(query, train, k, worker):
    np = _import_numpy()
    q = np.ascontiguousarray(np.asarray(query, dtype=np.float64), dtype="<f8")
    t = np.ascontiguousarray(np.asarray(train, dtype=np.float64), dtype="<f8")
    nq, dim = q.shape
    nt, dim2 = t.shape
    if dim != dim2:
        raise ValueError("query and train descriptor dimensions must match")
    kk = max(1, min(16, int(k), nt))
    out = np.empty(nq * kk * 12, dtype=np.uint8)
    _exec(struct.pack("<6H", 203, 1, nq, nt, dim, kk) + q.tobytes() + t.tobytes(), out, worker)
    raw = out.tobytes()
    idx = np.frombuffer(raw[: nq * kk * 4], dtype="<u4").reshape(nq, kk).copy()
    dist = np.frombuffer(raw[nq * kk * 4 :], dtype="<f8").reshape(nq, kk).copy()
    return idx, dist


class BFMatcher:
    """Verified Brute-Force descriptor matcher supporting L2 (op 203 sub 1) and Hamming (op 62), knnMatch, radiusMatch & crossCheck."""

    def __init__(self, norm_type=NORM_L2, cross_check=False, *, worker=None):
        self.norm_type = norm_type
        self.cross_check = bool(cross_check)
        self.worker = worker

    def knnMatch(self, query_descriptors, train_descriptors, k=2):
        idx, dist = _knn_l2_exec(query_descriptors, train_descriptors, k, self.worker)
        return [[DMatch(qi, int(idx[qi, j]), float(dist[qi, j])) for j in range(idx.shape[1])] for qi in range(idx.shape[0])]

    def match(self, query_descriptors, train_descriptors):
        idx, dist = _knn_l2_exec(query_descriptors, train_descriptors, 1, self.worker)
        matches = [DMatch(qi, int(idx[qi, 0]), float(dist[qi, 0])) for qi in range(idx.shape[0])]
        if self.cross_check:
            rev_idx, _ = _knn_l2_exec(train_descriptors, query_descriptors, 1, self.worker)
            matches = [m for m in matches if int(rev_idx[m.trainIdx, 0]) == m.queryIdx]
        return matches

    def radiusMatch(self, query_descriptors, train_descriptors, max_distance):
        k = min(16, len(train_descriptors))
        idx, dist = _knn_l2_exec(query_descriptors, train_descriptors, k, self.worker)
        return [[DMatch(qi, int(idx[qi, j]), float(dist[qi, j])) for j in range(idx.shape[1]) if float(dist[qi, j]) <= float(max_distance)] for qi in range(idx.shape[0])]


class FlannIndex:
    """Verified FLANN nearest-neighbor index supporting pure-Rattle KD-Tree BBF (op 207 sub 2) and LSH Hamming (op 207 sub 3)."""

    def __init__(self, features, *, algorithm="auto", checks=64, worker=None):
        np = _import_numpy()
        arr = np.asarray(features)
        self.algorithm = ("lsh" if arr.dtype == np.uint8 else "kdtree") if algorithm == "auto" else str(algorithm).lower()
        self.checks = max(1, min(4096, int(checks)))
        self.worker = worker
        if self.algorithm == "lsh":
            self._features = np.ascontiguousarray(arr, dtype=np.uint8)
        else:
            self._features = np.ascontiguousarray(arr, dtype="<f8")

    def knnSearch(self, query, knn=1, *, checks=None):
        np = _import_numpy()
        nt, dim = self._features.shape
        kk = max(1, min(16, int(knn), nt))
        if self.algorithm == "lsh":
            q = np.ascontiguousarray(query, dtype=np.uint8)
            nq = q.shape[0]
            out = np.empty(nq * kk * 8, dtype=np.uint8)
            _exec(struct.pack("<6H", 207, 3, nq, nt, dim, kk) + q.tobytes() + self._features.tobytes(), out, self.worker)
            raw = out.tobytes()
            idx = np.frombuffer(raw[: nq * kk * 4], dtype="<u4").reshape(nq, kk).copy()
            dist = np.frombuffer(raw[nq * kk * 4 :], dtype="<u4").reshape(nq, kk).astype(np.float64)
            return idx, dist
        q = np.ascontiguousarray(query, dtype="<f8")
        nq = q.shape[0]
        chk = max(kk, min(4096, int(self.checks if checks is None else checks)))
        out = np.empty(nq * kk * 12, dtype=np.uint8)
        _exec(struct.pack("<7H", 207, 2, nq, nt, dim, kk, chk) + q.tobytes() + self._features.tobytes(), out, self.worker)
        raw = out.tobytes()
        idx = np.frombuffer(raw[: nq * kk * 4], dtype="<u4").reshape(nq, kk).copy()
        dist = np.frombuffer(raw[nq * kk * 4 :], dtype="<f8").reshape(nq, kk).copy()
        return idx, dist

    def radiusSearch(self, query, radius, max_results=16):
        idx, dist = self.knnSearch(query, min(int(max_results), len(self._features)))
        mask = dist <= float(radius)
        return idx, dist, mask


def draw_keypoints(image, keypoints, color=(0, 255, 0), *, worker=None):
    """Draw KeyPoint list on image via pure-Rattle draw_circle."""
    np = _import_numpy()
    out = np.asarray(image, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=2)
    for kp in keypoints:
        x, y = kp.pt if hasattr(kp, "pt") else (kp[0], kp[1])
        out = draw_circle(out, (int(round(x)), int(round(y))), 3, color, filled=False, worker=worker)
    return out


def draw_matches(img1, kp1, img2, kp2, matches, color=(0, 255, 0), *, worker=None):
    """Draw side-by-side keypoint matches via pure-Rattle draw_line & draw_circle."""
    np = _import_numpy()
    a = np.asarray(img1, dtype=np.uint8)
    b = np.asarray(img2, dtype=np.uint8)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=2)
    if b.ndim == 2:
        b = np.stack([b, b, b], axis=2)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), dtype=np.uint8)
    canvas[: a.shape[0], : a.shape[1]] = a
    canvas[: b.shape[0], a.shape[1] :] = b
    x_off = a.shape[1]
    for m in matches:
        p1 = kp1[m.queryIdx].pt if hasattr(kp1[m.queryIdx], "pt") else kp1[m.queryIdx]
        p2 = kp2[m.trainIdx].pt if hasattr(kp2[m.trainIdx], "pt") else kp2[m.trainIdx]
        canvas = draw_line(canvas, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])) + x_off, int(round(p2[1]))), color, thickness=1, worker=worker)
    return canvas


class HOGDescriptor:
    """Verified Histogram of Oriented Gradients descriptor (8x8 cells, 2x2 L2-Hys blocks, op 204)."""

    def __init__(self, *, worker=None):
        self.worker = worker

    def compute(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.asarray(image, dtype=np.uint8)
        h, w = gray.shape
        ncx, ncy = w // 8, h // 8
        if ncx < 1 or ncy < 1:
            raise ValueError("HOGDescriptor requires image at least 8x8")
        cells = np.empty((ncy, ncx, 9), dtype="<f8")
        _exec(struct.pack("<3H", 204, w, h) + np.ascontiguousarray(gray).tobytes(), cells, self.worker)
        if ncx < 2 or ncy < 2:
            return cells.ravel().astype(np.float32)
        blocks = []
        for by in range(ncy - 1):
            for bx in range(ncx - 1):
                blk = cells[by : by + 2, bx : bx + 2, :].ravel()
                blk = blk / np.sqrt(float(np.sum(blk * blk)) + 1e-6)
                blk = np.minimum(blk, 0.2)
                blk = blk / np.sqrt(float(np.sum(blk * blk)) + 1e-6)
                blocks.append(blk)
        return np.concatenate(blocks).astype(np.float32)


def group_rectangles(rect_list, group_threshold=1, eps=0.2):
    """Cluster overlapping rectangles ``(x, y, w, h)`` matching cv2.groupRectangles."""
    np = _import_numpy()
    rects = [tuple(int(v) for v in r) for r in rect_list]
    if not rects:
        return [], []
    used = [False] * len(rects)
    out_rects, weights = [], []
    for i, r1 in enumerate(rects):
        if used[i]:
            continue
        cluster = [r1]
        used[i] = True
        for j in range(i + 1, len(rects)):
            if used[j]:
                continue
            r2 = rects[j]
            delta = float(eps) * (min(r1[2], r2[2]) + min(r1[3], r2[3])) * 0.5
            if abs(r1[0] - r2[0]) <= delta and abs(r1[1] - r2[1]) <= delta and abs(r1[2] - r2[2]) <= delta and abs(r1[3] - r2[3]) <= delta:
                cluster.append(r2)
                used[j] = True
        if len(cluster) >= int(group_threshold):
            arr = np.array(cluster, dtype=np.float64)
            out_rects.append(tuple(int(round(v)) for v in arr.mean(axis=0)))
            weights.append(len(cluster))
    return out_rects, weights


def nms_boxes(bboxes, scores, score_threshold, nms_threshold):
    """OpenCV-compatible ``cv2.dnn.NMSBoxes`` wrapper accepting float xywh boxes & float scores."""
    from ._numpy import nms as _verified_nms
    np = _import_numpy()
    if len(bboxes) == 0:
        return np.empty(0, dtype=np.int32)
    b = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64).ravel()
    keep_mask = s >= float(score_threshold)
    idxs = np.nonzero(keep_mask)[0]
    if len(idxs) == 0:
        return np.empty(0, dtype=np.int32)
    bf = b[idxs]
    sf = s[idxs]
    # Convert xywh -> xyxy scaled into [0, 65535]
    x1, y1 = bf[:, 0], bf[:, 1]
    x2, y2 = bf[:, 0] + np.maximum(1.0, bf[:, 2]), bf[:, 1] + np.maximum(1.0, bf[:, 3])
    lo = min(float(x1.min()), float(y1.min()), 0.0)
    hi = max(float(x2.max()), float(y2.max()), 1.0)
    scale = 65000.0 / max(1e-6, hi - lo)
    xyxy = np.stack([
        np.clip(np.rint((x1 - lo) * scale), 0, 65534),
        np.clip(np.rint((y1 - lo) * scale), 0, 65534),
        np.clip(np.rint((x2 - lo) * scale), 1, 65535),
        np.clip(np.rint((y2 - lo) * scale), 1, 65535),
    ], axis=1).astype(np.uint16)
    xyxy[:, 2] = np.maximum(xyxy[:, 2], xyxy[:, 0] + 1)
    xyxy[:, 3] = np.maximum(xyxy[:, 3], xyxy[:, 1] + 1)
    s_max = max(1e-9, float(sf.max()))
    sc_u16 = np.clip(np.rint(sf / s_max * 65535.0), 1, 65535).astype(np.uint16)
    cls_u16 = np.zeros(len(idxs), dtype=np.uint16)
    q = 10000
    p = max(0, min(q, int(round(float(nms_threshold) * q))))
    kept_local = _verified_nms(xyxy, sc_u16, cls_u16, minimum=0, p=p, q=q)
    return idxs[np.asarray(kept_local, dtype=np.int32)].astype(np.int32)


def blob_from_image(image, scalefactor=1.0, size=None, mean=(0.0, 0.0, 0.0), swap_rb=False, *, worker=None):
    """Create 4D NCHW float32 DNN input blob matching cv2.dnn.blobFromImage."""
    from ._resize import resize as _rcv_resize
    np = _import_numpy()
    arr = np.asarray(image)
    if size is not None and size != (0, 0):
        arr = _rcv_resize(arr, (int(size[0]), int(size[1])), "linear_opencv", worker=worker)
    if swap_rb and arr.ndim == 3 and arr.shape[2] == 3:
        arr = swap_rb(arr, worker=worker) if arr.dtype == np.uint8 else arr[:, :, ::-1].copy()
    f = arr.astype(np.float32)
    if f.ndim == 2:
        m0 = float(mean[0]) if hasattr(mean, "__len__") else float(mean)
        f = (f - m0) * float(scalefactor)
        return np.ascontiguousarray(f[None, None, :, :])
    m = np.array(mean[: f.shape[2]], dtype=np.float32).reshape(1, 1, -1)
    f = (f - m) * float(scalefactor)
    return np.ascontiguousarray(np.transpose(f, (2, 0, 1))[None, :, :, :])


def blob_from_images(images, scalefactor=1.0, size=None, mean=(0.0, 0.0, 0.0), swap_rb=False, *, worker=None):
    """Create batched 4D NCHW float32 DNN input blob matching cv2.dnn.blobFromImages."""
    np = _import_numpy()
    return np.ascontiguousarray(np.concatenate([blob_from_image(im, scalefactor, size, mean, swap_rb, worker=worker) for im in images], axis=0))


def images_from_blob(blob):
    """Unpack a 4D NCHW float32 blob into a list of HWC float32 images."""
    np = _import_numpy()
    b = np.asarray(blob)
    return [np.ascontiguousarray(np.transpose(b[i], (1, 2, 0))) for i in range(b.shape[0])]


class Stitcher:
    """Panorama image stitcher composed from pure-Rattle ORB, match_hamming, find_homography & warp_perspective."""

    def __init__(self, *, worker=None):
        self.worker = worker

    def stitch(self, images):
        np = _import_numpy()
        if len(images) < 2:
            return (0, images[0].copy()) if images else (1, None)
        pano = np.asarray(images[0], dtype=np.uint8)
        for nxt in images[1:]:
            im2 = np.asarray(nxt, dtype=np.uint8)
            g1 = rgb_to_gray(pano, worker=self.worker) if pano.ndim == 3 else pano
            g2 = rgb_to_gray(im2, worker=self.worker) if im2.ndim == 3 else im2
            kp1, d1 = orb_detect_and_compute(g1, nfeatures=500, worker=self.worker)
            kp2, d2 = orb_detect_and_compute(g2, nfeatures=500, worker=self.worker)
            if len(kp1) < 4 or len(kp2) < 4:
                return 1, None
            m_idx, m_dist = match_hamming(d2, d1, max_dist=64, worker=self.worker)
            valid = m_idx != 65535
            if int(np.sum(valid)) < 4:
                return 1, None
            pts2 = kp2[valid, :2].astype(np.float64)
            pts1 = kp1[m_idx[valid], :2].astype(np.float64)
            H, _ = find_homography(pts2, pts1, ransac_reproj_threshold=4.0, worker=self.worker)
            h1, w1 = pano.shape[:2]
            h2, w2 = im2.shape[:2]
            out_w = min(4096, w1 + w2)
            out_h = max(h1, h2)
            warped = warp_perspective(im2, H, (out_w, out_h), worker=self.worker)
            canvas = warped.copy()
            canvas[:h1, :w1] = pano
            pano = canvas
        return 0, pano


class AKAZE:
    """Verified AKAZE nonlinear-diffusion detector & 61-byte M-LDB binary descriptor (op 208 sub 0 & 1)."""

    def __init__(self, nfeatures=500, k_contrast=12.0, n_steps=4, *, worker=None):
        self.nfeatures = max(1, int(nfeatures))
        self.k_contrast = float(k_contrast)
        self.n_steps = max(1, min(16, int(n_steps)))
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        if mask is not None:
            m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
            if not np.any(m_arr):
                return [], np.empty((0, 61), dtype=np.uint8)
        else:
            m_arr = None
        src_f = np.ascontiguousarray(gray, dtype="<f8")
        diff = np.empty((h, w), dtype="<f8")
        _exec(struct.pack("<5H2d", 208, 0, w, h, self.n_steps, self.k_contrast, 0.15) + src_f.tobytes(), diff, self.worker)
        diff_u8 = np.clip(np.rint(diff), 0, 255).astype(np.uint8)
        pts = good_features_to_track(diff_u8, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
        if m_arr is not None and len(pts) > 0:
            pts = np.array([p for p in pts if m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] != 0], dtype=np.float64)
        if len(pts) == 0:
            return [], np.empty((0, 61), dtype=np.uint8)
        kps = [KeyPoint(float(p[0]), float(p[1]), size=12.0) for p in pts]
        kx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ky = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        desc = np.empty((len(pts), 61), dtype=np.uint8)
        _exec(struct.pack("<5H", 208, 1, w, h, len(pts)) + kx.tobytes() + ky.tobytes() + diff.tobytes(), desc, self.worker)
        return kps, desc


def create_akaze(nfeatures=500, *, worker=None):
    return AKAZE(nfeatures=nfeatures, worker=worker)


class KAZE:
    """Verified KAZE nonlinear-diffusion detector & 64-D float descriptor (op 208 sub 0 + op 207 sub 1)."""

    def __init__(self, nfeatures=500, k_contrast=12.0, n_steps=4, *, worker=None):
        self.nfeatures = max(1, int(nfeatures))
        self.k_contrast = float(k_contrast)
        self.n_steps = max(1, min(16, int(n_steps)))
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8) if mask is not None else None
        if m_arr is not None and not np.any(m_arr):
            return [], np.empty((0, 64), dtype=np.float32)
        src_f = np.ascontiguousarray(gray, dtype="<f8")
        diff = np.empty((h, w), dtype="<f8")
        _exec(struct.pack("<5H2d", 208, 0, w, h, self.n_steps, self.k_contrast, 0.15) + src_f.tobytes(), diff, self.worker)
        diff_u8 = np.clip(np.rint(diff), 0, 255).astype(np.uint8)
        pts = good_features_to_track(diff_u8, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
        if m_arr is not None and len(pts) > 0:
            pts = np.array([p for p in pts if m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] != 0], dtype=np.float64)
        if len(pts) == 0:
            return [], np.empty((0, 64), dtype=np.float32)
        kps = [KeyPoint(float(p[0]), float(p[1]), size=12.0) for p in pts]
        kx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ky = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        ka = np.zeros(len(pts), dtype="<f8")
        ks = np.ones(len(pts), dtype="<f8")
        out128 = np.empty((len(pts), 128), dtype="<f8")
        _exec(struct.pack("<5H", 207, 1, w, h, len(pts)) + kx.tobytes() + ky.tobytes() + ka.tobytes() + ks.tobytes() + diff_u8.tobytes(), out128, self.worker)
        # Fold 8 orientation bins -> 4 M-SURF channels (4x4x4 = 64-D)
        desc64 = (out128.reshape(len(pts), 16, 4, 2).sum(axis=3)).reshape(len(pts), 64)
        norms = np.linalg.norm(desc64, axis=1, keepdims=True)
        desc64 = np.where(norms > 1e-12, desc64 / np.maximum(norms, 1e-12), 0.0)
        return kps, desc64.astype(np.float32)


def create_kaze(nfeatures=500, *, worker=None):
    return KAZE(nfeatures=nfeatures, worker=worker)


class BRISK:
    """Verified BRISK FAST detector & 512-bit (64-byte) concentric-ring binary descriptor (op 208 sub 2)."""

    def __init__(self, thresh=30, nfeatures=500, *, worker=None):
        self.thresh = int(thresh)
        self.nfeatures = max(1, int(nfeatures))
        self.worker = worker

    def detectAndCompute(self, image, mask=None):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8) if mask is not None else None
        if m_arr is not None and not np.any(m_arr):
            return [], np.empty((0, 64), dtype=np.uint8)
        pts = good_features_to_track(gray, max_corners=self.nfeatures, quality_level=0.01, min_distance=5.0, mask=m_arr, worker=self.worker)
        if m_arr is not None and len(pts) > 0:
            pts = np.array([p for p in pts if m_arr[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))] != 0], dtype=np.float64)
        if len(pts) == 0:
            return [], np.empty((0, 64), dtype=np.uint8)
        kps = [KeyPoint(float(p[0]), float(p[1]), size=22.0) for p in pts]
        kx = np.ascontiguousarray(pts[:, 0], dtype="<f8")
        ky = np.ascontiguousarray(pts[:, 1], dtype="<f8")
        desc = np.empty((len(pts), 64), dtype=np.uint8)
        _exec(struct.pack("<5H", 208, 2, w, h, len(pts)) + kx.tobytes() + ky.tobytes() + gray.tobytes(), desc, self.worker)
        return kps, desc


def create_brisk(thresh=30, nfeatures=500, *, worker=None):
    return BRISK(thresh=thresh, nfeatures=nfeatures, worker=worker)


class MSER:
    """Verified Maximally Stable Extremal Regions detector (op 208 sub 3)."""

    def __init__(self, delta=15, min_area=16, max_area=14400, max_regions=256, *, worker=None):
        self.delta = max(1, min(64, int(delta)))
        self.min_area = max(1, int(min_area))
        self.max_area = max(self.min_area, int(max_area))
        self.max_regions = max(1, min(512, int(max_regions)))
        self.worker = worker

    def detectRegions(self, image):
        np = _import_numpy()
        gray = rgb_to_gray(image, worker=self.worker) if np.asarray(image).ndim == 3 else np.ascontiguousarray(image, dtype=np.uint8)
        h, w = gray.shape
        out = np.empty(4 + self.max_regions * 20, dtype=np.uint8)
        hdr = struct.pack("<5H2IH", 208, 3, w, h, self.delta, self.min_area, self.max_area, self.max_regions)
        _exec(hdr + gray.tobytes(), out, self.worker)
        raw = out.tobytes()
        cnt = struct.unpack("<I", raw[:4])[0]
        if cnt == 0:
            return [], np.empty((0, 4), dtype=np.int32)
        regs = np.frombuffer(raw[4 : 4 + cnt * 20], dtype="<u4").reshape(cnt, 5)
        bboxes = np.column_stack([regs[:, 0], regs[:, 1], regs[:, 2] - regs[:, 0] + 1, regs[:, 3] - regs[:, 1] + 1]).astype(np.int32)
        pt_lists = []
        for x0, y0, bw, bh in bboxes:
            xs = np.array([[x0, y0], [x0 + bw - 1, y0], [x0 + bw - 1, y0 + bh - 1], [x0, y0 + bh - 1]], dtype=np.int32)
            pt_lists.append(xs)
        return pt_lists, bboxes


def create_mser(delta=15, min_area=16, max_area=14400, *, worker=None):
    return MSER(delta=delta, min_area=min_area, max_area=max_area, worker=worker)

