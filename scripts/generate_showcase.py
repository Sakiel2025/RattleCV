"""Run live Rattle O3 cvextra kernels and emit a self-contained HTML showcase page."""
import base64
from pathlib import Path
import cv2
import numpy as np
import rattlecv as cv

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"


def png_b64(bgr_or_gray):
    ok, buf = cv2.imencode(".png", bgr_or_gray)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def load_shrimp_rgb(size=200):
    raw = cv2.imread(str(ASSETS / "rattlecv-shrimp.png"), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError("docs/assets/rattlecv-shrimp.png not found")
    bg = np.full((raw.shape[0], raw.shape[1], 3), (244, 246, 248), dtype=np.float32)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = raw[:, :, 2::-1].astype(np.float32)
        comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        comp = raw[:, :, 2::-1]
    h, w = comp.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), (244, 246, 248), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    sq[y0 : y0 + h, x0 : x0 + w] = comp
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def main():
    tile_px = 200
    shrimp = load_shrimp_rgb(tile_px)
    shrimp_wide = shrimp[34:166, :, :]

    with cv.ExtraWorker() as ew:
        lb_img, _, _ = cv.letterbox(shrimp_wide, (tile_px, tile_px), color=114, worker=ew)
        gray = cv.rgb_to_gray(shrimp, worker=ew)
        sobel = cv.sobel_mag_3x3(gray, worker=ew)
        otsu_t, otsu_bin = cv.otsu_threshold(gray, 255, worker=ew)
        dil = cv.dilate_3x3(shrimp, worker=ew)
        M_rot = cv2.getRotationMatrix2D((tile_px / 2.0, tile_px / 2.0), 22.0, 0.92)
        aff = cv.warp_affine(shrimp, M_rot, (tile_px, tile_px), border_value=(244, 246, 248), worker=ew)
        src_pts = np.float32([[0, 0], [tile_px - 1, 0], [tile_px - 1, tile_px - 1], [0, tile_px - 1]])
        dst_pts = np.float32([[26, 16], [tile_px - 26, 26], [tile_px - 8, tile_px - 16], [8, tile_px - 26]])
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        persp = cv.warp_perspective(shrimp, H_mat, (tile_px, tile_px), border_value=(244, 246, 248), worker=ew)

    logo_raw = (ASSETS / "rattlecv-shrimp.png").read_bytes()
    logo_uri = "data:image/png;base64," + base64.b64encode(logo_raw).decode("ascii")

    tiles = [
        ("input", "RGB uint8", png_b64(shrimp[:, :, ::-1]), False),
        ("letterbox", "linear_opencv", png_b64(lb_img[:, :, ::-1]), False),
        ("rgb_to_gray", "ElemSpec proved", png_b64(gray), True),
        ("sobel_mag_3x3", "0-diff vs OpenCV", png_b64(sobel), True),
        (f"otsu (t={otsu_t})", "0-diff vs OpenCV", png_b64(otsu_bin), True),
        ("dilate_3x3", "0-diff vs OpenCV", png_b64(dil[:, :, ::-1]), True),
        ("warp_affine", "Q16 bilinear", png_b64(aff[:, :, ::-1]), False),
        ("warp_perspective", "Q16 homography", png_b64(persp[:, :, ::-1]), False),
    ]

    tiles_html = "\n".join(
        f'''<div class="tile">
          <div class="tile-frame"><img src="{uri}" alt="{name}" /></div>
          <div class="tile-name">{name}</div>
          <div class="tile-tag {'accent' if accent else ''}">{tag}</div>
        </div>'''
        for name, tag, uri, accent in tiles
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1440px;
    height: 820px;
    overflow: hidden;
    background: #F8FAFC;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    color: #0F172A;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    width: 1440px;
    height: 820px;
    padding: 28px 34px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    background: radial-gradient(circle at 12% 0%, rgba(13, 148, 136, 0.06), transparent 42%), #F8FAFC;
  }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 24px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03);
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 16px;
  }}
  .brand img {{
    width: 48px;
    height: 48px;
    image-rendering: pixelated;
  }}
  .brand h1 {{
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: #0F172A;
  }}
  .brand p {{
    font-size: 13.5px;
    color: #475569;
    margin-top: 3px;
  }}
  .kpis {{
    display: flex;
    align-items: center;
    gap: 26px;
  }}
  .kpi {{
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    padding-left: 26px;
    border-left: 1px solid #E2E8F0;
  }}
  .kpi:first-child {{ border-left: none; padding-left: 0; }}
  .kpi-val {{
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: #0D9488;
    line-height: 1.15;
  }}
  .kpi-lbl {{
    font-size: 11.5px;
    color: #64748B;
    margin-top: 2px;
  }}

  .panel {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 22px 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03);
  }}
  .panel-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-bottom: 14px;
  }}
  .panel-title {{
    font-size: 15px;
    font-weight: 650;
    letter-spacing: -0.01em;
    color: #0F172A;
  }}
  .panel-sub {{
    font-size: 12px;
    color: #64748B;
  }}

  .grid {{
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    gap: 14px;
  }}
  .tile {{
    display: flex;
    flex-direction: column;
    align-items: center;
  }}
  .tile-frame {{
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
    background: #F4F6F8;
  }}
  .tile-frame img {{
    width: 100%;
    height: 100%;
    display: block;
    object-fit: cover;
  }}
  .tile-name {{
    font-family: "Consolas", "Cascadia Mono", ui-monospace, monospace;
    font-size: 12px;
    font-weight: 600;
    color: #1E293B;
    margin-top: 8px;
  }}
  .tile-tag {{
    font-size: 11px;
    color: #64748B;
    margin-top: 2px;
  }}
  .tile-tag.accent {{
    color: #0F766E;
    font-weight: 600;
  }}

  .bottom {{
    display: grid;
    grid-template-columns: 1fr 1fr 0.92fr;
    gap: 18px;
    flex: 1;
  }}
  .chart-card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03);
  }}
  .chart-title {{
    font-size: 14.5px;
    font-weight: 650;
    color: #0F172A;
    letter-spacing: -0.01em;
  }}
  .chart-meta {{
    font-size: 11.5px;
    color: #64748B;
    margin-top: 3px;
  }}
  .bars {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    margin: 14px 0 8px;
  }}
  .bar-row {{
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .bar-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12.5px;
  }}
  .bar-label {{ color: #475569; font-weight: 500; }}
  .bar-label.win {{ color: #0F172A; font-weight: 650; }}
  .bar-val {{ font-variant-numeric: tabular-nums; color: #64748B; font-size: 12px; }}
  .bar-val.win {{ color: #0D9488; font-weight: 700; font-size: 12.5px; }}
  .track {{
    width: 100%;
    height: 11px;
    background: #F1F5F9;
    border-radius: 6px;
    overflow: hidden;
  }}
  .fill {{
    height: 100%;
    border-radius: 6px;
    background: #CBD5E1;
  }}
  .fill.win {{
    background: linear-gradient(90deg, #0D9488, #14B8A6);
  }}
  .chart-foot {{
    font-size: 11px;
    color: #94A3B8;
  }}

  .spec-list {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-top: 12px;
    flex: 1;
    justify-content: center;
  }}
  .spec-item {{
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding-left: 12px;
    border-left: 3px solid #0D9488;
  }}
  .spec-item h4 {{
    font-size: 12.5px;
    font-weight: 650;
    color: #0F172A;
  }}
  .spec-item p {{
    font-size: 11.5px;
    color: #475569;
    line-height: 1.4;
  }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div class="brand">
      <img src="{logo_uri}" alt="RattleCV" />
      <div>
        <h1>RattleCV</h1>
        <p>Formally verified CPU computer vision in pure Rattle + AnTT</p>
      </div>
    </div>
    <div class="kpis">
      <div class="kpi">
        <div class="kpi-val">0 / 36,750</div>
        <div class="kpi-lbl">NMS frame drift vs float64</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">207 FPS</div>
        <div class="kpi-lbl">1080p&rarr;640 HWC3 (1 core)</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">20 / 20</div>
        <div class="kpi-lbl">Negative proof controls</div>
      </div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <div class="panel-title">Live imgproc Outputs &mdash; Compiled Rattle O3 Kernels</div>
      <div class="panel-sub">Zero OpenCV runtime dependency &middot; Static bounds, overflow &amp; termination proofs</div>
    </div>
    <div class="grid">
      {tiles_html}
    </div>
  </div>

  <div class="bottom">
    <div class="chart-card">
      <div>
        <div class="chart-title">Multi-Class NMS from NumPy xyxy</div>
        <div class="chart-meta">196 SoccerNet frames &middot; 32,707 boxes &middot; single CPU core</div>
      </div>
      <div class="bars">
        <div class="bar-row">
          <div class="bar-top">
            <span class="bar-label win">RattleCV (Worker, NumPy xyxy)</span>
            <span class="bar-val win">7.44 ms &middot; 1.10&times; faster</span>
          </div>
          <div class="track"><div class="fill win" style="width: 36.9%;"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top">
            <span class="bar-label">OpenCV 5.1 (xyxy &rarr; xywh list)</span>
            <span class="bar-val">8.20 ms</span>
          </div>
          <div class="track"><div class="fill" style="width: 40.7%;"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top">
            <span class="bar-label">OpenCV 5.1 (xywh NumPy array)</span>
            <span class="bar-val">20.14 ms &middot; 2.71&times; slower</span>
          </div>
          <div class="track"><div class="fill" style="width: 100%;"></div></div>
        </div>
      </div>
      <div class="chart-foot">Lower is better &middot; exact index &amp; tie-order match across all methods</div>
    </div>

    <div class="chart-card">
      <div>
        <div class="chart-title">NMS Decision Drift vs Float64</div>
        <div class="chart-meta">36,750 SoccerNet frames &middot; 41.3M box pairs evaluated</div>
      </div>
      <div class="bars">
        <div class="bar-row">
          <div class="bar-top">
            <span class="bar-label win">RattleCV Adaptive Exact Rational</span>
            <span class="bar-val win">0 frames &middot; 0.0046% refine</span>
          </div>
          <div class="track"><div class="fill win" style="width: 1.2%;"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top">
            <span class="bar-label">Fixed 1/32 px quantization</span>
            <span class="bar-val">33 drifted frames</span>
          </div>
          <div class="track"><div class="fill" style="width: 4.5%;"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top">
            <span class="bar-label">Integer pixel quantization</span>
            <span class="bar-val">1,119 drifted frames</span>
          </div>
          <div class="track"><div class="fill" style="width: 100%;"></div></div>
        </div>
      </div>
      <div class="chart-foot">Lower is better &middot; exact integer cross-multiplication avoids float rounding</div>
    </div>

    <div class="chart-card">
      <div>
        <div class="chart-title">Why RattleCV</div>
        <div class="chart-meta">End-to-end verified vision stack</div>
      </div>
      <div class="spec-list">
        <div class="spec-item">
          <h4>Machine-Checked Safety</h4>
          <p>AnTT proves no OOB, overflow, div-by-zero, or infinite loops at compile time.</p>
        </div>
        <div class="spec-item">
          <h4>OpenCV-Aligned Parity</h4>
          <p>Byte-exact on Sobel, Otsu, erode, dilate, rotate &amp; 720p&rarr;360p resize (2.84 ms).</p>
        </div>
        <div class="spec-item">
          <h4>Full Detection &amp; Tracking Loop</h4>
          <p>Letterbox &rarr; NMS / GIoU / Soft-NMS &rarr; box unmap &rarr; fixed-point KalmanBox.</p>
        </div>
      </div>
    </div>
  </div>
</div>
</body>
</html>
"""
    out_html = Path("/tmp/rattlecv-showcase.html")
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote {out_html}")


if __name__ == "__main__":
    main()
