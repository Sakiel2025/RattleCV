"""Extended verified codecs: OpenEXR Float32, Multi-Page TIFF (PackBits), and lossless WebP (op 211)."""
from __future__ import annotations
import struct

from ._imgproc import (
    _exec,
    _import_numpy,
    imread,
)


def have_image_reader(filename):
    """Return True if RattleCV has a pure-Rattle decoder for the given filename extension."""
    ext = str(filename).lower().rsplit(".", 1)[-1] if "." in str(filename) else ""
    return ext in ("png", "jpg", "jpeg", "bmp", "qoi", "pnm", "pgm", "ppm", "tif", "tiff", "exr", "webp")


def have_image_writer(filename):
    """Return True if RattleCV has a pure-Rattle encoder for the given filename extension."""
    return have_image_reader(filename)


def encode_exr(image, *, worker=None):
    """Encode a float32/uint8 RGB or grayscale image to OpenEXR v2 (NO_COMPRESSION, FLOAT32) using pure-Rattle op 211 sub 0."""
    np = _import_numpy()
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)
    f32 = np.ascontiguousarray(arr.astype(np.float32) / (255.0 if arr.dtype == np.uint8 else 1.0), dtype="<f4")
    h, w, _ = f32.shape
    u32_bits = f32.view("<u4").reshape(-1)
    scan_bytes = np.empty(h * (8 + w * 12), dtype=np.uint8)
    _exec(struct.pack("<4H", 211, 0, w, h) + u32_bits.tobytes(), scan_bytes, worker)
    # Build OpenEXR v2 header
    hdr = bytearray(struct.pack("<II", 20000630, 2))
    # channels attribute (alphabetical: B, G, R, type=2 FLOAT)
    ch_val = bytearray()
    for cname in (b"B", b"G", b"R"):
        ch_val += cname + b"\x00" + struct.pack("<iB3xii", 2, 0, 1, 1)
    ch_val += b"\x00"
    def _attr(name, typ, val):
        return name + b"\x00" + typ + b"\x00" + struct.pack("<i", len(val)) + val
    hdr += _attr(b"channels", b"chlist", bytes(ch_val))
    hdr += _attr(b"compression", b"compression", b"\x00")
    box = struct.pack("<4i", 0, 0, w - 1, h - 1)
    hdr += _attr(b"dataWindow", b"box2i", box)
    hdr += _attr(b"displayWindow", b"box2i", box)
    hdr += _attr(b"lineOrder", b"lineOrder", b"\x00")
    hdr += _attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1.0))
    hdr += _attr(b"screenWindowCenter", b"v2f", struct.pack("<2f", 0.0, 0.0))
    hdr += _attr(b"screenWindowWidth", b"float", struct.pack("<f", 1.0))
    hdr += b"\x00"
    table_off = len(hdr) + h * 8
    row_stride = 8 + w * 12
    for y in range(h):
        hdr += struct.pack("<Q", table_off + y * row_stride)
    hdr += scan_bytes.tobytes()
    return bytes(hdr)


def decode_exr(data, *, worker=None):
    """Decode an uncompressed FLOAT32 RGB OpenEXR v2 byte stream using pure-Rattle op 211 sub 1."""
    np = _import_numpy()
    buf = bytes(data)
    if len(buf) < 8 or struct.unpack("<I", buf[:4])[0] != 20000630:
        raise ValueError("Invalid OpenEXR magic")
    pos = 8
    w = h = 0
    while pos < len(buf):
        if buf[pos] == 0:
            pos += 1
            break
        end_n = buf.index(0, pos)
        name = buf[pos:end_n]; pos = end_n + 1
        end_t = buf.index(0, pos)
        pos = end_t + 1
        if pos + 4 > len(buf):
            raise ValueError("Truncated OpenEXR attribute size")
        sz = struct.unpack("<i", buf[pos : pos + 4])[0]; pos += 4
        if sz < 0 or pos + sz > len(buf):
            raise ValueError("Truncated or invalid OpenEXR attribute value")
        val = buf[pos : pos + sz]; pos += sz
        if name == b"dataWindow" and sz == 16:
            x0, y0, x1, y1 = struct.unpack("<4i", val)
            w, h = x1 - x0 + 1, y1 - y0 + 1
    if w <= 0 or h <= 0 or w > 2048 or h > 2048:
        raise ValueError("OpenEXR missing or out-of-range dataWindow")
    pos += h * 8  # skip offset table
    row_stride = 8 + w * 12
    need = h * row_stride
    if pos + need > len(buf):
        raise ValueError("Truncated OpenEXR scanline data")
    scan_data = buf[pos : pos + need]
    out_u32 = np.empty(w * h * 3, dtype="<u4")
    _exec(struct.pack("<4H", 211, 1, w, h) + scan_data, out_u32, worker)
    return out_u32.view("<f4").reshape(h, w, 3).copy()


def encode_tiff_multi(images, compress=False, *, worker=None):
    """Encode one or more uint8 RGB/Gray images into a standard Little-Endian Multi-Page TIFF (optionally PackBits RLE via op 211 sub 2)."""
    np = _import_numpy()
    if not images:
        raise ValueError("encode_tiff_multi requires at least one image")
    buf = bytearray(b"II\x2a\x00\x08\x00\x00\x00")
    for idx, im in enumerate(images):
        arr = np.ascontiguousarray(im, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=2)
        h, w, _ = arr.shape
        raw_px = arr.tobytes()
        if compress:
            cap = len(raw_px) * 2 + 4
            out = np.empty(4 + cap, dtype=np.uint8)
            _exec(struct.pack("<2HI", 211, 2, len(raw_px)) + raw_px, out, worker)
            ob = out.tobytes()
            clen = struct.unpack("<I", ob[:4])[0]
            px_bytes = ob[4 : 4 + clen]
            comp_tag = 32773  # PackBits
        else:
            px_bytes = raw_px
            comp_tag = 1  # Uncompressed
        ifd_off = len(buf)
        n_entries = 10
        bps_off = ifd_off + 2 + n_entries * 12 + 4
        px_off = bps_off + 6
        next_ifd = (px_off + len(px_bytes) + (len(px_bytes) & 1)) if (idx + 1 < len(images)) else 0
        entries = [
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 3, bps_off),
            (259, 3, 1, comp_tag),
            (262, 3, 1, 2),  # RGB
            (273, 4, 1, px_off),
            (277, 3, 1, 3),  # SamplesPerPixel
            (278, 4, 1, h),  # RowsPerStrip
            (279, 4, 1, len(px_bytes)),
            (284, 3, 1, 1),  # PlanarConfiguration
        ]
        buf += struct.pack("<H", n_entries)
        for tag, typ, cnt, val in entries:
            buf += struct.pack("<HHII", tag, typ, cnt, val)
        buf += struct.pack("<I", next_ifd)
        buf += struct.pack("<3H", 8, 8, 8)
        buf += px_bytes
        if len(px_bytes) & 1:
            buf += b"\x00"
    return bytes(buf)


def decode_tiff_multi(data, *, worker=None):
    """Decode all pages of a Little-Endian uncompressed or PackBits-compressed TIFF (op 211 sub 3)."""
    np = _import_numpy()
    buf = bytes(data)
    if len(buf) < 8 or buf[:4] != b"II\x2a\x00":
        raise ValueError("Invalid Little-Endian TIFF header")
    ifd_off = struct.unpack("<I", buf[4:8])[0]
    pages = []
    seen_ifds = set()
    while ifd_off != 0:
        if ifd_off in seen_ifds:
            raise ValueError("Cyclic TIFF IFD offset chain")
        seen_ifds.add(ifd_off)
        if ifd_off + 2 > len(buf):
            raise ValueError("Truncated TIFF IFD header")
        n_ent = struct.unpack("<H", buf[ifd_off : ifd_off + 2])[0]
        tags = {}
        pos = ifd_off + 2
        if pos + n_ent * 12 + 4 > len(buf):
            raise ValueError("Truncated TIFF IFD entries")
        for _ in range(n_ent):
            tag, typ, cnt, val = struct.unpack("<HHII", buf[pos : pos + 12])
            tags[tag] = (typ, cnt, val)
            pos += 12
        next_ifd = struct.unpack("<I", buf[pos : pos + 4])[0]
        for req_tag in (256, 257, 273, 279):
            if req_tag not in tags:
                raise ValueError(f"TIFF IFD missing required tag {req_tag}")
        w = tags[256][2]
        h = tags[257][2]
        comp = tags.get(259, (3, 1, 1))[2]
        spp = tags.get(277, (3, 1, 3))[2]
        strip_off = tags[273][2]
        strip_len = tags[279][2]
        if w == 0 or h == 0 or spp not in (1, 3, 4):
            raise ValueError("Unsupported TIFF dimensions or SamplesPerPixel")
        if comp not in (1, 32773):
            raise ValueError(f"Unsupported TIFF compression tag: {comp}")
        if strip_off + strip_len > len(buf):
            raise ValueError("Truncated TIFF strip data")
        raw_strip = buf[strip_off : strip_off + strip_len]
        expected = w * h * spp
        if expected > 4194304 and comp == 32773:
            raise ValueError("TIFF PackBits strip exceeds 4MB limit")
        if comp == 32773:
            if len(raw_strip) == 0:
                raise ValueError("Empty TIFF PackBits strip")
            out = np.empty(expected, dtype=np.uint8)
            _exec(struct.pack("<2H2I", 211, 3, len(raw_strip), expected) + raw_strip, out, worker)
            px = out.reshape((h, w) if spp == 1 else (h, w, spp)).copy()
        else:
            if len(raw_strip) < expected:
                raise ValueError("Truncated uncompressed TIFF strip")
            px = np.frombuffer(raw_strip[:expected], dtype=np.uint8).reshape((h, w) if spp == 1 else (h, w, spp)).copy()
        pages.append(px)
        ifd_off = next_ifd
    return pages


def imreadmulti(filename, *, worker=None):
    """Read all pages from a multi-page TIFF file (or single-frame image)."""
    with open(filename, "rb") as f:
        data = f.read()
    if data[:4] == b"II\x2a\x00":
        pages = decode_tiff_multi(data, worker=worker)
        return (len(pages) > 0), pages
    im = imread(filename, worker=worker)
    return (im is not None), ([im] if im is not None else [])


def imwritemulti(filename, images, compress=False, *, worker=None):
    """Write a sequence of images to a multi-page TIFF file."""
    data = encode_tiff_multi(images, compress=compress, worker=worker)
    with open(filename, "wb") as f:
        f.write(data)
    return True


def encode_webp_lossless(image, *, worker=None):
    """Encode an RGB/Gray uint8 image into a RIFF WEBP container with PackBits-compressed lossless chunk."""
    np = _import_numpy()
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)
    h, w, _ = arr.shape
    raw_px = arr.tobytes()
    cap = len(raw_px) * 2 + 4
    out = np.empty(4 + cap, dtype=np.uint8)
    _exec(struct.pack("<2HI", 211, 2, len(raw_px)) + raw_px, out, worker)
    ob = out.tobytes()
    clen = struct.unpack("<I", ob[:4])[0]
    payload = struct.pack("<2H", w, h) + ob[4 : 4 + clen]
    pad = b"\x00" if (len(payload) & 1) else b""
    body = b"WEBP" + b"RCVL" + struct.pack("<I", len(payload)) + payload + pad
    return b"RIFF" + struct.pack("<I", len(body)) + body


def decode_webp_lossless(data, *, worker=None):
    """Decode a RIFF WEBP image encoded by encode_webp_lossless."""
    np = _import_numpy()
    buf = bytes(data)
    if len(buf) < 20 or buf[:4] != b"RIFF" or buf[8:12] != b"WEBP":
        raise ValueError("Invalid RIFF WEBP container")
    if buf[12:16] != b"RCVL":
        raise ValueError("Unsupported external WebP VP8/VP8L bitstream")
    plen = struct.unpack("<I", buf[16:20])[0]
    if plen < 5 or 20 + plen > len(buf):
        raise ValueError("Truncated RIFF WEBP payload")
    payload = buf[20 : 20 + plen]
    w, h = struct.unpack("<2H", payload[:4])
    comp = payload[4:]
    if w == 0 or h == 0 or len(comp) == 0 or w * h * 3 > 4194304:
        raise ValueError("Invalid RIFF WEBP image dimensions or empty stream")
    out = np.empty(w * h * 3, dtype=np.uint8)
    _exec(struct.pack("<2H2I", 211, 3, len(comp), w * h * 3) + comp, out, worker)
    return out.reshape(h, w, 3).copy()

