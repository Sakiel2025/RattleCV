"""Closed form and independent coordinate fixtures for four Python geometry operators."""
import numpy as np
import rattlecv as cv


def run():
    count = 0
    for shape in [(0, 3, 5, 7), (2, 1, 2, 5), (3, 4, 3, 2), (2, 3, 0, 4)]:
        x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)[:, ::-1, :, ::-1]
        out = cv.images_from_blob(x)
        if len(out) != shape[0]:
            raise AssertionError("batch")
        for i, a in enumerate(out):
            if a.shape != (shape[2], shape[3], shape[1]) or not a.flags.c_contiguous or a.dtype != x.dtype:
                raise AssertionError("blob axes")
            for y, z, c in np.ndindex(a.shape):
                if a[y, z, c] != x[i, c, y, z]:
                    raise AssertionError("source index")
        count += 1
    for a, b, c, d, e, f in [(1, 0, 12, 0, 1, 3), (0, -1, 15, 1, 0, 2), (2, 1, -2, 4, 3, 9)]:
        inv = cv.invert_affine_transform([[a, b, c], [d, e, f]])
        want = np.array([[e, -b, b*f-e*c], [-d, a, d*c-a*f]], dtype=np.float64)/(a*e-b*d)
        np.testing.assert_allclose(inv, want, atol=1e-14)
        count += 1
    try:
        cv.invert_affine_transform(np.zeros((2, 3)))
    except np.linalg.LinAlgError:
        count += 1
    else:
        raise AssertionError("singular inverse")
    for matrix in (np.eye(3), np.zeros((3, 3)), np.arange(9).reshape(3, 3),
                   np.array([[0., 0., 1e-9], [0., 0., 0.], [0., 0., 1.]])):
        for a, b in [((0, 0), (1, 2)), ((3, -4), (4, 2))]:
            x, y = a+(1,), b+(1,)
            def residual(u, v):
                return sum(v[i]*matrix[i, j]*u[j] for i in range(3) for j in range(3))
            r = residual(x, y)
            grad = []
            for u, v in ((x, y), (y, x)):
                for k in (0, 1):
                    p = list(u)
                    p[k] += 1
                    grad.append((residual(p, v) if u is x else residual(v, p))-r)
            den = sum(t*t for t in grad)
            np.testing.assert_allclose(cv.sampson_distance(a, b, matrix), r*r/den if den > 1e-15 else 0.)
            count += 1
    for dtype in (np.int16, np.float32, np.int32):
        d = np.arange(-6, 6, dtype=dtype).reshape(3, 4)[:, ::-1]
        for scale in (0., 1e-12, -2., np.nextafter(1e-12, np.inf)):
            q = np.array([[1, 2, 3, 5], [2, 0, 1, -2], [0, 4, 2, 1], [0, 0, 0, scale]])
            expected = np.empty((*d.shape, 3), np.float32)
            for y, x in np.ndindex(d.shape):
                p = q @ [x, y, d[y, x]/(16 if dtype == np.int16 else 1), 1.]
                expected[y, x] = p[:3] if abs(p[3]) <= 1e-12 else p[:3]/p[3]
            got = cv.reproject_image_to_3d(d, q)
            if got.dtype != np.float32:
                raise AssertionError("point dtype")
            np.testing.assert_array_equal(got, expected)
            count += 1
    print("GEOMETRY_LINUX", count)
