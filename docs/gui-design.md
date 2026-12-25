# RattleCV 纯 Rattle GUI 方案备忘

本文档记录在**不依赖 GTK/Qt/SDL/Tkinter 等外部 C GUI 库**的前提下，使用纯 Rattle（基于标准库 `std::net` / `std::os::unix` 与已验证视觉内核）为 RattleCV 实现可视化界面（对标 OpenCV `highgui` + 绘图原语）的三种技术路线与分阶段规划。

---

## 一、共同前置：纯 Rattle 形式化验证绘图原语

无论选择哪种显示后端，以下绘图内核都可以在 `vision/src/lib.rt` 中以 `#[total]` 纯整数实现并过 AnTT 零越界验证：

- `draw_rect_rgb`：实心/空心矩形框（目标检测框可视化，支持线宽与裁剪）
- `draw_line_rgb`：Bresenham 整数直线（光流矢量、关键点匹配连线）
- `draw_circle_rgb`：Midpoint 整数圆（FAST/ORB 关键点标注）
- `draw_text_5x7_rgb`：内置 5×7 点阵 ASCII 字体（类别标签与置信度标注）

---

## 二、三种纯 Rattle 显示后端路线

### 路线 1：纯 Rattle 零依赖本地 WebGUI（推荐，实用性最高）
- **核心机制**：使用 Rattle 标准库 `std::net::TcpListener` 构建静态 PIE 本地预览进程（`cvview`），将内存图像经已验证的 `encode_bmp`（浏览器原生直接渲染，无需 PNG/JPEG 库）或 MJPEG 字节流推送至本地浏览器。
- **交互能力**：支持 `imshow(title, img)`、多图同屏对比、检测框/光流叠加、基于 HTTP 表单/查询参数的 `createTrackbar` 调参以及 `waitKey` 阻塞等待。
- **优势**：
  - 100% 纯 Rattle 静态二进制，零系统 GUI 库依赖；
  - 天然兼容 **WSL2、SSH 远程服务器、Docker 容器与无头 Linux**；
  - 绘图原语、BMP 编码与 HTTP 路径解析均可纳入 Rattle 静态安全检查。
- **证明边界**：像素绘制与 BMP 编码在形式化证明范围内；TCP 监听循环与浏览器渲染位于 `#[unconfined]` I/O 边界之外。

### 路线 2：纯 Rattle 原生 X11 / Wayland 窗口客户端（硬核原生窗口）
- **核心机制**：Linux 的 X11（`/tmp/.X11-unix/X0`）与 Wayland（`$XDG_RUNTIME_DIR/wayland-0`）本质均为 Unix Domain Socket 二进制协议。纯 Rattle 可通过 `std::os::unix` 直连套接字发送 `CreateWindow` / `MapWindow` / `PutImage`（BGRA 像素）并读取 `KeyPress` / `Expose` 事件，无需链接 `libX11.so` 即可弹出原生窗口（WSL2 的 WSLg 亦自带 XWayland）。
- **局限**：
  - 需处理 `~/.Xauthority` 认证、像素深度/字节序与窗口事件细节；
  - 适合极简 `imshow` / `waitKey`，不适合复杂 UI 控件与中文排版；
  - 无桌面/纯 SSH 环境下不可用。

### 路线 3：纯 Rattle 终端图像预览（极简轻量）
- **核心机制**：将图像经已验证的 `resize` 缩放到终端尺寸，直接以 ANSI 24-bit TrueColor 半块字符（`▀`）或 Kitty/Sixel 图形协议输出到 stdout。
- **优势**：几十行纯 Rattle 即可完成并验证，适合命令行快速排障与演示。

---

## 三、建议落地顺序

1. **Phase 1（绘图原语）**：在 `vision/src/lib.rt` 实现并验证 `draw_rect_rgb`、`draw_line_rgb`、`draw_circle_rgb`，接入 `cvextra` 与 Python API。
2. **Phase 2（零依赖预览器）**：优先实现路线 1（纯 Rattle `TcpListener` + `encode_bmp` 的 `cvview`）与路线 3（终端 TrueColor 预览）。
3. **Phase 3（可选探索）**：按需补充路线 2 的极简纯 Rattle X11 原生窗口后端。

## 当前 WebGUI 的联动与回放

从仓库根目录运行 `PYTHONPATH=python python python/demo_gui.py`，打开终端输出的本机地址。

- 在 Grid 中用滚轮缩放，按住 Alt 加左键或中键拖动平移。点击缩放比例重置，Maximize 单独查看窗口，Restore 返回。Shift 加滚轮可将滚轮事件交给应用。
- 对同一批输入的多个窗口设置相同的正整数 `history_group` 和相同的 `history` 容量。从第一帧开始，每次采样为每个窗口各调用一次 `imshow`，即使原图未改变也要提交。独立时间轴请使用不同的组或保留默认设置。
- Stream 模式按窗口帧号配对，同组画面解码完成后一起更新。每个窗口最多缓存两个待配对样本。过慢的客户端可能跳帧。帧号是窗口内的提交序号，不能自动校准不同采集频率或不同起始时间的摄像头。
- 回放读取录制时的尺寸、元数据和滑杆快照，滑杆只读。滑杆反映服务端收到图像时的控件状态。异步算法如需精确记录实际使用的参数，请同时在 `meta` 中传入。选中帧被环形缓存淘汰后，联动窗口恢复实时显示。
- 传输测试的运行方法和测量范围见 [GUI 流基准](../benchmarks/gui-stream.md)。
