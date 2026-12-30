"""Runtime construction, guard, and native round-trip checks for all 9 feature/matcher/stitcher classes."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    # Deterministic textured 32x32 checkerboard/corner image for feature detectors
    yy, xx = np.mgrid[0:32, 0:32]
    img = (((xx // 4 + yy // 4) % 2) * 200 + 20).astype(np.uint8)
    zero_mask = np.zeros((32, 32), dtype=np.uint8)

    # 1. SIFT: mask mismatch raises ValueError, tiny/zero-mask returns (0, 128) float32, normal detects
    sift = cv.SIFT(nfeatures=16)
    try:
        sift.detectAndCompute(img, mask=np.zeros((16, 16), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError on SIFT mask mismatch")
    kp0, d0 = sift.detectAndCompute(img, mask=zero_mask)
    assert kp0 == [] and d0.shape == (0, 128) and d0.dtype == np.float32
    kp_s, d_s = sift.detectAndCompute(img)
    assert len(kp_s) == d_s.shape[0] and d_s.shape[1] == 128 and d_s.dtype == np.float32
    count += 1

    # 2. BFMatcher: knnMatch, match (with cross_check), radiusMatch
    q = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    t = np.array([[0.0, 0.1], [10.0, 0.2], [50.0, 50.0]], dtype=np.float32)
    bf = cv.BFMatcher(cross_check=True)
    m = bf.match(q, t)
    assert len(m) == 2 and m[0].trainIdx == 0 and m[1].trainIdx == 1
    km = bf.knnMatch(q, t, k=2)
    assert len(km) == 2 and len(km[0]) == 2
    rm = bf.radiusMatch(q, t, max_distance=1.0)
    assert len(rm[0]) == 1 and len(rm[1]) == 1
    count += 1

    # 3. FlannIndex: kdtree (float) and lsh (uint8) + radiusSearch
    fk = cv.FlannIndex(t)
    assert fk.algorithm == "kdtree"
    idx_k, dst_k = fk.knnSearch(q, knn=1)
    assert idx_k.shape == (2, 1) and int(idx_k[0, 0]) == 0 and int(idx_k[1, 0]) == 1
    _, _, rmask = fk.radiusSearch(q, radius=1.0, max_results=2)
    assert rmask.shape == (2, 2) and bool(rmask[0, 0]) is True
    count += 1

    bu = np.array([[0, 0, 0, 0], [255, 255, 255, 255]], dtype=np.uint8)
    fl = cv.FlannIndex(bu)
    assert fl.algorithm == "lsh"
    idx_l, dst_l = fl.knnSearch(bu, knn=1)
    assert int(idx_l[0, 0]) == 0 and int(idx_l[1, 0]) == 1 and dst_l[0, 0] == 0.0
    count += 1

    # 4. HOGDescriptor: <8x8 raises ValueError; 16x16 returns 36-D float32
    hog = cv.HOGDescriptor()
    try:
        hog.compute(np.zeros((4, 4), dtype=np.uint8))
    except ValueError:
        count += 1
    else:
        raise AssertionError("expected ValueError for <8x8 HOG image")
    fv = hog.compute(img[:16, :16])
    assert fv.dtype == np.float32 and fv.shape == (36,) and np.all(np.isfinite(fv))
    count += 1

    # 5. Stitcher: 0 images -> (1, None); 1 image -> (0, copy); 2 flat images -> (1, None)
    st = cv.Stitcher()
    assert st.stitch([]) == (1, None)
    rc1, p1 = st.stitch([img])
    assert rc1 == 0 and np.array_equal(p1, img) and p1 is not img
    rc2, p2 = st.stitch([np.zeros((16, 16), dtype=np.uint8), np.zeros((16, 16), dtype=np.uint8)])
    assert rc2 == 1 and p2 is None
    count += 1

    # 6. AKAZE: zero mask -> (0, 61) uint8; textured -> (N, 61) uint8
    ak = cv.AKAZE(nfeatures=16, n_steps=2)
    kp_a0, d_a0 = ak.detectAndCompute(img, mask=zero_mask)
    assert kp_a0 == [] and d_a0.shape == (0, 61) and d_a0.dtype == np.uint8
    kp_a, d_a = ak.detectAndCompute(img)
    assert len(kp_a) == d_a.shape[0] and d_a.shape[1] == 61 and d_a.dtype == np.uint8
    count += 1

    # 7. KAZE: zero mask -> (0, 64) float32; textured -> (N, 64) float32
    kz = cv.KAZE(nfeatures=16, n_steps=2)
    kp_k0, d_k0 = kz.detectAndCompute(img, mask=zero_mask)
    assert kp_k0 == [] and d_k0.shape == (0, 64) and d_k0.dtype == np.float32
    kp_k, d_k = kz.detectAndCompute(img)
    assert len(kp_k) == d_k.shape[0] and d_k.shape[1] == 64 and d_k.dtype == np.float32
    count += 1

    # 8. BRISK: zero mask -> (0, 64) uint8; textured -> (N, 64) uint8
    br = cv.BRISK(nfeatures=16)
    kp_b0, d_b0 = br.detectAndCompute(img, mask=zero_mask)
    assert kp_b0 == [] and d_b0.shape == (0, 64) and d_b0.dtype == np.uint8
    kp_b, d_b = br.detectAndCompute(img)
    assert len(kp_b) == d_b.shape[0] and d_b.shape[1] == 64 and d_b.dtype == np.uint8
    count += 1

    # 9. MSER: flat image -> ([], (0, 4) int32); blob image -> valid regions/bboxes
    mser = cv.MSER(delta=10, min_area=9, max_area=400)
    pts0, bb0 = mser.detectRegions(np.full((24, 24), 100, dtype=np.uint8))
    assert pts0 == [] and bb0.shape == (0, 4) and bb0.dtype == np.int32
    blob = np.full((24, 24), 20, dtype=np.uint8)
    blob[6:16, 6:16] = 220
    pts1, bb1 = mser.detectRegions(blob)
    assert len(pts1) == bb1.shape[0] and bb1.shape[1] == 4 and bb1.dtype == np.int32
    count += 1

    print("FEATCLASSES_LINUX", count)


if __name__ == "__main__":
    run()
