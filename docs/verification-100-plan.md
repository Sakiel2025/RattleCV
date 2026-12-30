# RattleCV 三个 100% 验证目标

## 当前进度

<!-- public-coverage:start -->

| 固定范围 | 已验收的完整契约 | 待验收 | 距目标还差 |
|---|---:|---:|---:|
| 非 Python 组合算子 | 0/266（0.00%） | 61 | 266 |
| 全部算子 | 46/312（14.74%） | 61 | 266 |
| 全部公开符号 | 198/551（35.93%） | 132 | 353 |

三个范围逐层包含，不能相加。待验收项仍计入缺口。只有公开接口的完整契约通过验收，才计入已验收列。

## 待验收明细

| 契约类型 | 已验收 | 待验收 |
|---|---:|---:|
| 非组合算子 | 0/266 | 61 |
| Python 组合算子 | 46/46 | 0 |
| 常量 | 76/163 | 71 |
| 类 | 33/33 | 0 |
| 图形界面 | 32/32 | 0 |
| 调试 | 8/8 | 0 |
| 管理接口 | 3/3 | 0 |

其中 13 项因排序修复涉及共享模块而重验，已包含在待验收数中。

`CMP_EQ`, `CMP_GE`, `CMP_GT`, `CMP_LE`, `CMP_LT`, `CMP_NE`, `REDUCE_AVG`, `REDUCE_MAX`, `REDUCE_MIN`, `REDUCE_SUM`, `ROTATE_180`, `ROTATE_90_CLOCKWISE`, `ROTATE_90_COUNTERCLOCKWISE`

**待验收算子**　`absdiff`、`accumulate`、`accumulate_product`、`accumulate_square`、`accumulate_weighted`、`adaptive_classify`、`add`、`add_weighted`、`bilinear_q8`、`bitwise_and`、`bitwise_not`、`bitwise_or`、`bitwise_xor`、`box_blur_3x3`、`calc_hist`、`clip_rect`、`compare_mask`、`conv3x3_i32`、`convert_scale_abs`、`copy_make_border`、`count_non_zero`、`crop_roi`、`detect`、`dilate_3x3`、`dilate_5x5`、`diou_above`、`divide`、`equalize_hist`、`erode_3x3`、`erode_5x5`、`find_non_zero`、`flip`、`gaussian_blur_3x3`、`giou_above`、`hsv_to_rgb`、`in_range`、`integral`、`letterbox_unmap_rect`、`lut`、`magnitude`、`mean_std_dev`、`median_blur_3x3`、`min_max_loc`、`multiply`、`nms`、`nv12_to_rgb`、`patch_nans`、`pixel_max`、`pixel_min`、`rect32_iou_above`、`rgb_to_gray`、`rgb_to_hsv`、`rotate`、`scale_add`、`scharr`、`sobel_mag_3x3`、`soft_nms_score`、`sqrt`、`subtract`、`swap_rb`、`threshold_binary`

内核功能证明已验收 **0/266**。这项单独统计，不直接计入上方三个目标。

**已有内核证明、尚未验收公开契约的算子共 0 项**，其中 0 项待验收。

<!-- public-coverage:end -->

## 当前阻塞

- **标记识别存在歧义。** `DICT_4X4_50` 的 1 号标记逆时针旋转 90° 后与 17 号完全相同。Linux 检测器将旋转后的 1 号识别为 17 号。现有码表保持不变，这项暂不验收。[查看字典反例](../verification/dictionaries-contract.md)
- **公开接口证明仍有缺口。** 需逐项核对 Python 参数转换、数据传输、实际内核调用和返回值。ByteTrack 还需证明两阶段匹配及剩余集合满足参考规格。

[最新覆盖率报告](../verification/reports/latest.md) · [逐项验证清单](../verification/obligations.json) · [历史记录](#历史记录)

## 1. 冻结三个分母

基线取自 2026-12-26 的本地工作区，HEAD 为 `23dea0c`，包含未提交修改。[注册表](../python/rattlecv/_assets/algorithm_registry.json) 的原始文件 SHA-256 为 `77B4398FF7F2DF1579B434733E5D3397EC9C83F31A3F4DADD6192F156597BC58`。附录保存了按名称划分的完整快照。换行转换可能改变文件哈希，审计时也要比较成员。

固定范围包含 266 个非组合算子、46 个 Python 组合算子和 239 个其他公开符号。旧注册表标签只用于追溯，详见[原始基线](#原始基线)。

1. 把附录导入版本控制下的基线清单，按公开名称分配稳定 ID。迁移后端时保持原组，重命名时保留映射。删除、禁用或失去映射都不能自动算通过。
2. 每次构建另算当前版本的全部导出及全部算子。比较实际导出、类型存根和注册表，新增项必须登记。发布时固定基线和当前版本均要达标。
3. 分开公布“全部公开契约验证率”和“算子功能正确性证明率”。前者包含常量和协议。若要求 551 项都对应算法定理，这个目标不适用于当前 API 结构。

## 2. 先把一项做透

### 试点一，精确 IoU 判定

**2026-12-27 进展**　[协议检查器](../verification/wire_proof.py)已在 [#133](https://github.com/Sakiel2025/RattleCV/actions/runs/52118600500) 通过 12 个协议负控，17 个任务全部成功，另有 70 个内核负控通过日志审计。新增检查覆盖输入约束、分派顺序、单次调用结束标记、38 和 40 字节的所有正长度分段读取，以及 C 桥接层 78 种收发计数状态下的缓冲区切片。[几何检查器](../verification/rect_geometry.py)在本地通过了 169 种端点次序的符号面积恒等式与三个规格变异检查。[持久工作进程检查器](../verification/worker_proof.py)核对了正长度字节请求的缓冲区来源、长度、锁内调用和错误分支，7 个负控均在本地被拒绝。[Linux 差分测试](../verification/rect_linux.py)在 WSL 上完成 1,352 次真实调用。本地 Linux 加固测试 27 项全部通过。[路径检查器](../verification/transport_selectors.py)覆盖 12 个选择分支组合及 16 个 Linux 产物配对，另有 3 个负控。[组合契约](../verification/rect42-contract.md)的实时状态见页首。公开路径需单独核验 CI 运行版本、两份二进制摘要、源文件摘要、两条传输路径及内核负控。任一缺失时不计入已完成项。

沿 [Python 包装](../python/rattlecv/_imgproc.py) 的 `rect32_iou_above` → [op 42](../extra_cli/src/main.rt) → [Rattle 内核](../vision/src/lib.rt) → [AnTT 规格](../vision/specs/Lib.antt) 逐层检查。

1. 写独立规格。合法输入为两个非退化、坐标属于 u32 的轴对齐矩形及 u16 的 p、q，满足 0 ≤ p ≤ q 且 q > 0。用数学整数定义两轴重叠长度、交集面积 I 和并集面积 U。要求返回真当且仅当 I/U > p/q。
2. 证明 I 的几何含义、I 不超过任一面积、U > 0，以及中间运算无溢出。每个面积小于 2⁶⁴，面积和小于 2⁶⁵，乘以 u16 后小于 2⁸¹。还要检查转成 u128 之前的计算。
3. 证明交叉相乘与分数比较等价，将定理连接到生产函数的返回值。交换矩形对称性作为推论。不得用同一段实现同时定义规格与被证对象。
4. 检查字段顺序、字节序、op 编号、合法矩形构造和布尔解码。分别规定 q=0、p>q、退化矩形和越界整数的公开失败行为。CLI 的 None 与 Python 异常之间也需要对应关系。
5. 负控把严格大于改为大于等于。两个相同矩形且 p=q=1 时必须返回假。要求正确版本通过、错误版本因目标义务失败。语法错误、超时、缺依赖不算负控成功。

若只证明了内核，先登记“内核通过，公开路径待证”。若现有工具无法表达 Python 语义，保留缺口，单独公布条件性内核结论。

### 试点二，两阶段 ByteTrack 关联

当前 [bytetrack_associate](../python/rattlecv/_imgproc.py) 在 Python 中划分置信度、计算代价、调用 Hungarian 并合并结果。先冻结输入类型、有限值要求、阈值顺序、相等时的分组、空输入和并列代价规则。

1. 写两阶段参考规格。高分集合取 s ≥ high，低分集合取 low ≤ s < high。第一阶段使用全部轨迹，第二阶段只使用第一阶段剩余轨迹。明确返回的是未匹配高分检测。
2. 查清 Hungarian 是先分配后过滤，还是直接做带约束优化。写明未匹配代价和并列解规则。若宣称最优，证明对应目标的最优性。不能用索引不重复代替最优性。
3. 将决定结果的逻辑迁入可验证内核，或证明 Python 组合等价。证明代价矩阵、局部到全局索引、两阶段输出及剩余集合均符合参考规格。
4. 负控分别引入轨迹重复使用、阈值错分和局部索引未映射。空匹配必须在存在明确可接受匹配的样例下被规格拒绝。

验收范围限于单次关联。完整跟踪器的轨迹创建、失活和历史状态需要独立规格。

## 3. 把试点扩展到全部算子

按依赖顺序推进。先用每组最困难的一个实例验证工具能力，再批量复用。下面的分组用于安排工作，计数以附录唯一名称为准。

1. **重审 29 项。** 给每个已有定理写出它实际约束的输出，特别检查 Hungarian、OBB IoU、WBF、run_batch。结果范围、合法索引、非空聚类只能作为局部性质。对每项尝试构造一个满足现有定理但明显错误的实现。
2. **像素、布局和 SIMD。** 建立逐元素映射、饱和、舍入、通道、步长和边界引理。先验证 absdiff 和位运算。证明向量主体、尾部及每条生产分支等价于同一标量规格。覆盖长度 0、1、31、32、33 等边界用例。
3. **滤波、变换和几何。** 为邻域、锚点、边界外推、插值及裁剪建立公共规格。证明每个输出像素的值。对连通分量允许标签重命名，对轮廓明确起点、方向及退化情形。
4. **检测与跟踪。** 从矩形和排序引理推进到 NMS、OBB、融合与两阶段关联。既要证明每个保留项合法，也要证明每个丢弃项都有依据。区分稳定顺序与允许的多解。
5. **数值、3D 和迭代算法。** 明确浮点运算顺序、舍入、NaN、无穷、奇异输入和失败状态。分别记录位级参考等价与实数误差界。误差界必须由输入条件和算法推出。RANSAC 等先固定随机源和停止规则，另证对外承诺的概率或收敛性质。
6. **编解码与文件接口。** 按支持的格式子集证明解析、解码和错误处理。无损往返还要配合独立格式规格，避免编码器和解码器共享同一错误。JPEG 按量化与变换规则验收。
7. **完成 B 组 46 项。** 逐项选择迁移核心逻辑、复用已证内核并证明组合、或验证序列化和环境协议。每次迁移同时核查 dtype、形状、异常、别名、返回顺序和旧版本兼容性。重新扫描 A 组中类似 ByteTrack 的混合路径。

## 4. 完成 C 组 239 个公开契约

| 类型 | 数量 | 每项需要证明的内容 |
|---|---:|---|
| 常量 | 163 | 独立规范中的值、类型和别名，导出映射及实际消费位置的解释一致 |
| 类 | 33 | 构造条件、全部公开方法、状态不变量、失败后的状态和生命周期 |
| GUI | 32 | 事件顺序、窗口状态、同步、缓冲区所有权和释放协议 |
| 调试 | 8 | 差分统计、数据转换、记录内容和重放一致性，按接口选取 |
| 管理接口 | 3 | algorithm_info、list_algorithms、nonfree_enabled 对注册表和配置的查询语义 |

每个类必须展开方法清单，任一必需方法未证则整类待完成。常量可以用一个通用定理覆盖整张映射表，但要证明实际导出由该表生成且与独立规范相符。仅运行断言或检查生成文件相同，记录为测试证据。

明确 GUI 的观察边界。例如证明发出的帧和事件序列，单列浏览器、驱动、文件系统及运行时假设。若某项行为无法在现有逻辑中表达，标为阻塞，记录最小复现和需要扩展的能力。

## 5. 让 CI 根据证据计数

验收 `detect` 和 `nms` 时，从同一次运行下载 `verified-binaries` 构建包并核对 GitHub 返回的压缩包摘要。向 `verification/accept_public.py` 传入 `--binaries <ZIP路径>`。脚本核对提交号、包内清单和已测试的 `cvextra` 摘要，并记录 `cvpipe` 摘要。缺包时这两项继续待验收。工作流仅保留构建包 3 天。

保留现有 [Linux 工作流](../.github/workflows/verify.yml)。下载同一次全量运行的运行信息、作业信息和原始日志压缩包后，用以下命令预览符合条件的公开契约。加上 `--apply` 才会写入，写入后自动重新生成报告并校验增量。输入文件需从 GitHub 直接取得，脚本只核验一致性。

```text
python verification/accept_public.py RUN.json JOBS.json LOGS.zip --revision SHA
```

核验要求运行版本在当前历史中、原提交已登记同一义务、当前证明摘要与日志一致。审核 op 42 时还要核对内核证据和被测试的二进制。较早的成功记录不能补签后续新增证明。

1. `verification/baseline.json` 保存附录分组。`verification/obligations.json` 为每项记录独立规格、前置条件、返回与异常、全部实现分支、必需定理、允许的环境假设及负控。
2. 构建时记录源码、规格、依赖、工具链、构建配置及产物摘要。校验实际检查器输出与目标声明一一对应。定理名称存在、手填标签或旧版本绿色日志均不够。
3. 验证关键定理确实引用生产实现。检查不可满足的前置条件、恒真结论、未证假设及旁路。数学规格是否足够强要逐项复核，并记录复核版本。
4. 对每个符号生成状态和缺失义务。分开保留内核、公开接口、机器码三个层次。没有证据时默认待证。只有所有必需路径都通过才增加分子。
5. 输出可追溯的 `coverage.json` 和人可读报告。任何回退、证据过期或漏登记均使检查失败。建设期允许已登记的历史缺口，最终发布要求缺口为零。

```text
passed(s) = reviewed_spec(s)
         AND complete_path_inventory(s)
         AND nonempty_required_obligations(s)
         AND all_required_proofs_checked_for_this_build(s)
         AND public_behavior_refines_spec(s)
         AND no_undeclared_assumptions(s)
         AND required_negative_controls_passed(s)

coverage(S) = count(s in S where passed(s)) / size(S)
```

逐项公布可信基础。若把 Python 包装、NumPy 运算或 IPC 正确性直接作为假设，只能报告相应条件下的内核结果。机器码模型样例对比、OpenCV 差分、性能基准和 Wheel 安装测试分别保留，均不能替代全称定理。

## 6. 每批交付与最终验收

- [ ] 第一批冻结 551 项，复核 29 项，跑通 op 42 正例和错误比较符负控，输出真实起点。
- [ ] 第二批验证 ByteTrack 组合路径，选一个 SIMD、一个浮点和一个 GUI 状态接口试做。记录工具链限制后再估算剩余工期。
- [ ] 后续按第 3、4 节分批完成。每批提交规格、实现、证明、负控和覆盖率差异，保留失败日志与未完成项。
- [ ] 在临时分支对候选提交执行全量 Linux 验证。按 [CI 选择逻辑](../scripts/ci_plan.py) 显式确认模式为 full。修复后重新验证最终 SHA，检查必需作业和步骤没有被跳过。
- [ ] 从干净检出重建证据。固定集合分别达到 266/266、312/312、551/551，当前版本无遗漏。按整数检查，不用四舍五入后的百分数判断。
- [ ] 发布报告列出规格、证明链接、假设、例外和工具版本。若任一项只达到部分性质，公布实际计数和缺口，不声明三个 100%。

## 历史记录

### 原始基线

| 固定集合 | 原标签统计 | 目标 | 通过条件 |
|---|---:|---:|---|
| A，原先未标为 Python 组合的算子 | 29/266，10.9% | 266/266 | 每个公开算子的实际执行路径满足完整功能规格 |
| A + B，全部算子 | 29/312，9.3% | 312/312 | 在 A 基础上再验证 46 个组合算子 |
| A + B + C，全部公开符号 | 29/551，5.3% | 551/551 | 再完成 239 个其他符号各自适用的契约证明 |

[注册表生成脚本](../scripts/sync_registry.py) 通过手工集合分配标签。29 是旧标签数，不能直接作为新标准下的起点。A 中另有 237 个算子标为安全与终止。设重审后原 29 项中有 k 项通过，若其他项尚未审计，待验收量依次为 266−k、312−k、551−k。**三个集合嵌套，同一个通过项只做一次证明。**

### 公开契约验收

<!-- evidence:start -->

[52073753176](https://github.com/Sakiel2025/RattleCV/actions/runs/52073753176) （1 项） · [52108904262](https://github.com/Sakiel2025/RattleCV/actions/runs/52108904262) （4 项） · [52205880189](https://github.com/Sakiel2025/RattleCV/actions/runs/52205880189) （8 项） · [52267887232](https://github.com/Sakiel2025/RattleCV/actions/runs/52267887232) （5 项） · [52305660340](https://github.com/Sakiel2025/RattleCV/actions/runs/52305660340) （17 项） · [52469347236](https://github.com/Sakiel2025/RattleCV/actions/runs/52469347236) （30 项） · [52489967714](https://github.com/Sakiel2025/RattleCV/actions/runs/52489967714) （13 项） · [52496622972](https://github.com/Sakiel2025/RattleCV/actions/runs/52496622972) （46 项） · [52700408508](https://github.com/Sakiel2025/RattleCV/actions/runs/52700408508) （42 项） · [52719672477](https://github.com/Sakiel2025/RattleCV/actions/runs/52719672477) （11 项） · [52730808779](https://github.com/Sakiel2025/RattleCV/actions/runs/52730808779) （21 项）

<!-- evidence:end -->

第 134 至 138 次运行均通过全部 17 项作业和 70 个内核负对照。第 138 次运行新增验收 33 个公开符号。此后传输层输入有改动，该轮证据未用于验收 `rect32_iou_above`。

第 139 至 144 次运行均成功。第 144 次运行对应提交 `ca75a72`，17 项作业全部通过。验收脚本核对了 12 个分片、70 个内核负向用例、证明摘要及二进制产物。新增的 8 个非组合算子为 `adaptive_classify`、`bilinear_q8`、`clip_rect`、`diou_above`、`giou_above`、`letterbox_unmap_rect`、`rect32_iou_above` 和 `soft_nms_score`。另验收 Python 组合算子 `clip_line`。

### 内核证明进展

| 验证轮次 | 非 Python 组合算子 | 全部算子 | 负向验证用例 | 证据状态 |
|---|---:|---:|---:|---|
| [#121](https://github.com/Sakiel2025/RattleCV/actions/runs/52063491709) | 28/266（10.53%） | 28/312（8.97%） | 49 | 历史版本已验收 |
| [#129](https://github.com/Sakiel2025/RattleCV/actions/runs/52106433656) | 33/266（12.41%） | 33/312（10.58%） | 57 | 全量通过，已核验日志 |
| [#130](https://github.com/Sakiel2025/RattleCV/actions/runs/52107154750) | 40/266（15.04%） | 40/312（12.82%） | 65 | 全量通过，已核验日志 |
| [#132](https://github.com/Sakiel2025/RattleCV/actions/runs/52108904262) | 43/266（16.17%） | 43/312（13.78%） | 70 | 全量通过，已核验日志 |

原始基线中的 29 是旧注册表标签数。第 121 轮的 28 是通过审查的内核项数，分母为 266 或 312。第 132 轮比第 121 轮多 15 项已验收内核证明。内核或验证脚本变更后，历史证据只适用于原提交，[自动生成的覆盖率报告](../verification/reports/latest.md)已匹配第 132 轮的验证输入。

### 各批验证范围

[统计与直方图契约](../verification/stats-contract.md)覆盖 7 项。核对归约轴、掩码、四通道截断、相关系数和直方图分箱。123 次 Linux 对照通过。

[几何与图像批次契约](../verification/geometry-contract.md)核对通道坐标、仿射逆变换、Sampson 距离和三维重投影。28 次 Linux 对照通过。浮点矩阵求逆依赖 NumPy，不保证病态矩阵的统一误差界。

[光流文件读写](../verification/flow-contract.md)核对宽高顺序、双分量字节地址和分块读取。非法维度在写入前拒绝，文件截断会引发 ValueError。35 次 Linux 对照通过。

[排序与首个位置契约](../verification/order-contract.md)覆盖 5 项。修复降序索引在无符号零、有符号最小值和 NaN 上的顺序错误。141 次 Linux 对照通过。修改共享模块后，13 个选项常量和 3 个标量接口的旧验收记录需重新核验。

[通道与布局契约](../verification/layout-contract.md)覆盖 9 个 Python 算子。核对切片共享、重复写入、空维度及拼接坐标。9 个错误变体被拒绝，92 次 Linux 对照通过。

[累计算子契约](../verification/accum-contract.md)复用 op 192 的加法、乘法和加权内核，另核对两阶段广播和独立舍入。4 个错误变体均被拒绝，84 次 Linux 对照通过。

[单帧检测契约](../verification/pipeline-contract.md)覆盖 detect 与 nms。已核对索引、稳定排序、阈值和类别，8 个错误变体均被拒绝，102 次 Linux 对照通过。

混合算术 7 项已接入[分路径契约](../verification/mixed-contract.md)，本地 Linux 148 次对照通过，等待全量 CI。

[浮点逐元素契约](../verification/float-contract.md)覆盖乘法、除法、缩放加法、向量模长、平方根、NaN 替换和比较掩码。核对广播索引、舍入顺序和除法阈值，不保证算术结果的 NaN 载荷。10 个错误变体和 100 个 Linux 用例均已检查。

[图像变换契约](../verification/planes-contract.md)覆盖翻转、旋转、区域裁剪和二值阈值的 8 位与 16 位路径。8 个错误变体均被拒绝，1,440 次 Linux 对照通过。裁剪先将输入连续化，显式步长只接受紧密行宽。

[第 151 轮](https://github.com/Sakiel2025/RattleCV/actions/runs/52445593112)通过全量验收，17 个算子与当前源码匹配，其中 3 项恢复验收，14 项首次验收。第 144 轮之后需要重验的 94 项现已全部恢复。

[高斯模糊契约](../verification/gauss-contract.md)按两个方向的权重推导 3×3 模板，核对常量填充、复制边缘和不重复边缘的反射。5 个错误变体均被拒绝，216 个 Linux 对照通过。

[第 150 轮](https://github.com/Sakiel2025/RattleCV/actions/runs/52307377026)的负向分片 8 被取消，整轮不计入验收。新增的 [3×3 整数相关契约](../verification/conv-contract.md)检查系数顺序、边缘清零、有符号解码及范围。4 个错误变体均被拒绝，146 个 Linux 用例通过。

**第 149 轮复核**　[全量运行](https://github.com/Sakiel2025/RattleCV/actions/runs/52305660340)恢复验收 87 个常量和 4 个 Python 组合算子。随后的测试文件变更影响了 12 项证明摘要，连同 4 个新增邻域算子共 16 项，须按更新后的提交验收。

**共享文件重验**　修复三通道查找表空图像在工作进程中抛出异常的问题，并在发送前拒绝非法掩码尺寸。共享包装文件的摘要改变，第 144 轮验收的范围中有 94 项在第 149、151 轮重新核验。历史版本的 117 项与当前版本分开统计。

**第 144 轮历史结果**　[#144 全量验证](https://github.com/Sakiel2025/RattleCV/actions/runs/52267887232)新增验收 79 项，包括 9 个算子、65 个常量和 5 个图形界面接口。本批待验收已清零，仍有 434 个公开符号未完成完整契约证明。

**优先批次一**　[变长字节数组契约](../verification/array-contract.md)覆盖 `swap_rb` 和 `count_non_zero` 的参数检查、数组布局、分段读写、内核调用及结果解码。Linux 对照包含负步长、空数组、跨缓冲区请求和连续复用工作进程。按数组接口的索引语义验证，不包含 NumPy 底层实现。

**优先批次二**　[位运算契约](../verification/bitwise-contract.md)覆盖与、或、异或、取反，包含无掩码、逐像素掩码和逐元素掩码。已检查 8 个错误变体和 184 个 Linux 用例。带掩码路径在发送前检查掩码元素数和通道数，非法尺寸不再传入工作进程。

**优先批次三**　[查找表与范围契约](../verification/lookup-contract.md)覆盖 `lut` 的共享 256 项表和平面 3×256 表两条路由，以及 `in_range` 的单通道和三通道闭区间掩码。已检查 5 个错误变体和 114 个 Linux 用例，样本覆盖全部 256 个字节值。空的三通道图像不进入工作进程。

**优先批次四**　[灰度转换契约](../verification/gray-contract.md)覆盖 `rgb_to_gray` 的三条传输路径：一次性字节流、分段发送 工作进程和共享内存工作进程。已检查 13 个错误变体和 84 个 Linux 用例。分段发送 与共享内存传输的检查可复用于其余使用这两种传输的算子。

**优先批次五**　[平面邻域契约](../verification/planar-contract.md)覆盖 `box_blur_3x3`、`sobel_mag_3x3`、`erode_3x3`、`dilate_3x3`：每个平面一帧，经字节流、分段发送 或共享内存传输；腐蚀和膨胀另有交织 HWC3 路由。已检查 22 个错误变体和 345 个 Linux 用例，对照独立的填充窗口参考实现。

[线段裁剪契约](../verification/clipline-contract.md)验证了四条边的闭区间求交、相切保留、空集返回以及端点舍入。按实际双精度运算和近似平行阈值定义，未声称与精确实数几何完全一致。

[形态学选项契约](../verification/morph-contract.md)覆盖 6 种操作和 3 种结构元素。Linux 穷举宽高各 1 至 63 的全部 11,907 个掩码。仅计选项，算子本身另验。

[标记字典核验](../verification/dictionaries-contract.md)穷举了三个字典的 37,300 对不同编号及其相对旋转。5×5 和 6×6 最小汉明距离分别为 3 和 6。**4×4 暂不验收**。1 号逆时针旋转 90° 与 17 号完全相同，Linux 实测会误识别。保留原码表，以免已经打印的标记失效。

[颜色选项契约](../verification/colors-contract.md)核对 27 个颜色转换选项，包括通道交换次序、透明通道和 4 个扩展模式。只计入常量，不代表转换算子的数值精度已证明。

[图像选项契约](../verification/imageopts-contract.md)覆盖 7 个标记、4 个直方图方法和 3 个轮廓方法，仅核对选择的图形和公式。[矩形契约](../verification/rect16-contract.md)覆盖裁剪和逆映射。两种传输路径共通过 512 次 Linux 对照，验收还要求全量日志中出现相应记录。

早期已验收 `list_algorithms` 和四项本地 GUI 契约。后四项为 `current_ui_framework`、`get_trackbar_pos`、`get_window_image_rect` 和 `set_mouse_callback`，范围限于本地 GUI 状态。163 项常量一致性检查另计。

**B 组本批 5 项**　[标量算子契约](../verification/scalar-contract.md)覆盖 `get_optimal_dft_size` 的最小二次幂性质，以及 `have_image_reader` 和 `have_image_writer` 的文件名扩展名判断。后两项不推断实际文件一定能读写。三项共用 6 个负控，只在全量日志和源码摘要核验后计入。另有 [批处理协议契约](../verification/batch-contract.md)覆盖 `command` 的命令构造和 `encode` 的逐帧序列化，共 7 个负控。五项同时属于 312 和 551 两个集合。

**管理接口本批 2 项**　[能力查询契约](../verification/capability-contract.md)覆盖 `algorithm_info` 的注册表副本、未知键和可用性判断，以及 `nonfree_enabled` 的后端选择与握手。检查器覆盖 64 组配置观察和 7 个负控。WSL 启用隔离测试后端后，11 项测试均通过。握手只能证明协议响应符合预期。

**类本批 4 项**　[对象契约](../verification/records-contract.md)覆盖 `KeyPoint`、`DMatch`、`Frame` 和 `NonFreeAlgorithmError`，共 8 个负控。清单补录了 33 个类中 123 项直接写入的公开实例字段，按类分别计数。字段清单本身不贡献覆盖率。

**常量累计提交 87 项**　[色表编号契约](../verification/palette-contract.md)核对 `COLORMAP_*` 的整数绑定、导出、op 187 参数和原生分支。22 次替换原生色表的负控逐项被拒绝。WSL 双路径差分覆盖 22 × 256 × 2 个 RGB 输出。色标取自项目现有实现并单独冻结，不声明与其他库逐像素相同，也不计入算子证明。

[数值选项契约](../verification/options-contract.md)另覆盖 6 个比较选项、3 个旋转方向和 4 个归约方法，共 13 个逐项变异检查。WSL 对照检查包含 588 个比较结果、48 次旋转和 8 次归约。

**GUI 本批 5 项**　[本地队列和快照契约](../verification/localui-contract.md)覆盖 `poll_key`、`wait_key`、`wait_key_ex`、`get_window_property` 和 `save_window_parameters`。9 个负控包括原生键码非负约束。直接向私有队列注入负值不满足此前提。未验证浏览器交付或调度时限。

**固定长度请求新增 5 项**　[单次调用契约](../verification/fixed-contract.md)覆盖 GIoU、DIoU、线性 Soft-NMS、自适应分类和 Q8 双线性插值。已复现并修复大分子截断、不同记录的字段相互填补两类错误。现在先单独检查每条记录，非法输入直接抛出异常。7 个 Python 负控和 4 个 CLI 负控另计，第 144 次全量运行已核验对应的内核负控。

## 附录：冻结的符号名单

以下名单按原注册表分类，后续迁移不改变成员。A1 与 A2 合为 A，C 按类型拆分。

### A1 原功能标签（29）

`adaptive_classify`、`adaptive_detect`、`associate_greedy`、`bilinear_q8`、`box_blur_3x3`、`calc_hist`、`copy_make_border`、`detect`

`dilate_3x3`、`diou_above`、`equalize_hist`、`erode_3x3`、`flip`、`gaussian_blur_3x3`、`giou_above`、`hungarian`

`nms`、`obb_iou`、`obb_nms`、`otsu_threshold`、`resize`、`rgb_to_gray`、`rotate`、`run_batch`

`sobel_mag_3x3`、`soft_nms_score`、`swap_rb`、`threshold_binary`、`wbf`


### A2 原安全与终止标签（237）

`absdiff`、`accumulate`、`accumulate_product`、`accumulate_square`、`accumulate_weighted`、`adaptive_threshold`、`add`、`add_weighted`

`apply_color_map`、`approx_poly_dp`、`arc_length`、`arrowed_line`、`bilateral_filter`、`bitwise_and`、`bitwise_not`、`bitwise_or`

`bitwise_xor`、`blob_from_image`、`blob_from_images`、`bounding_rect`、`box_blur`、`box_points`、`brief_descriptors`、`build_optical_flow_pyramid`

`bytetrack_associate`、`calc_covar_matrix`、`calc_optical_flow_farneback`、`calibrate_camera`、`calibrate_hand_eye`、`cam_shift`、`canny`、`cart_to_polar`

`ciou`、`clahe`、`clip_rect`、`compare_mask`、`compose_rt`、`connected_components`、`connected_components_with_stats`、`contour_area`

`conv3x3_i32`、`convert_scale_abs`、`convex_hull`、`corner_harris`、`corner_min_eigen_val`、`corner_sub_pix`、`count_non_zero`、`create_akaze`

`create_background_subtractor_knn`、`create_background_subtractor_mog2`、`create_brisk`、`create_kaze`、`create_mser`、`create_sift`、`create_stereo_bm`、`create_stereo_sgbm`

`crop_roi`、`cvt_color`、`dct`、`decode_bmp`、`decode_exr`、`decode_jpeg`、`decode_png`、`decode_pnm`

`decode_qoi`、`decode_tiff_multi`、`decode_webp_lossless`、`decompose_essential_mat`、`dehaze_dcp`、`detail_enhance`、`determinant`、`dft`

`dilate`、`dilate_5x5`、`distance_transform`、`distance_transform_with_labels`、`divide`、`draw_chessboard_corners`、`draw_circle`、`draw_contours`

`draw_ellipse`、`draw_keypoints`、`draw_line`、`draw_marker`、`draw_matches`、`draw_rect`、`draw_text`、`edge_preserving_filter`

`eigen`、`encode_bmp`、`encode_exr`、`encode_jpeg`、`encode_png`、`encode_pnm`、`encode_qoi`、`encode_tiff_multi`

`encode_webp_lossless`、`erode`、`erode_5x5`、`estimate_affine_2d`、`exp`、`fast_corners`、`fast_nl_means_denoising`、`fast_nl_means_denoising_colored`

`fft_2d`、`fill_convex_poly`、`fill_poly`、`filter_2d`、`filter_speckles`、`find_chessboard_corners`、`find_contours`、`find_essential_mat`

`find_fundamental_mat`、`find_homography`、`find_non_zero`、`find_transform_ecc`、`fisheye`、`fit_ellipse`、`fit_line`、`flood_fill`

`gaussian_blur`、`gemm`、`get_affine_transform`、`get_gaussian_kernel`、`get_perspective_transform`、`get_rect_sub_pix`、`get_rotation_matrix_2d`、`get_structuring_element`

`get_text_size`、`good_features_to_track`、`grabcut`、`guided_filter`、`harris_response`、`hough_circles`、`hough_lines`、`hough_lines_p`

`hsv_to_rgb`、`hu_moments`、`idct`、`idft`、`ifft_2d`、`imdecode`、`imencode`、`imread`

`imreadmulti`、`imwrite`、`imwritemulti`、`in_range`、`init_undistort_rectify_map`、`inpaint`、`integral`、`invert`

`kmeans_pp`、`lab_to_rgb`、`laplacian`、`laplacian_blend`、`letterbox`、`letterbox_unmap_rect`、`log`、`lut`

`magnitude`、`mahalanobis`、`marching_squares`、`match_hamming`、`match_shapes`、`match_template`、`mean_shift`、`mean_std_dev`

`median_blur`、`median_blur_3x3`、`merge_mertens`、`min_area_rect`、`min_enclosing_circle`、`min_max_loc`、`moments`、`morphology_ex`

`msrcr_retinex`、`mul_spectrums`、`mul_transposed`、`multiply`、`nms_boxes`、`normalize`、`nv12_to_rgb`、`optical_flow_bm`

`optical_flow_lk`、`optical_flow_pyr_lk`、`orb_descriptors`、`orb_detect_and_compute`、`patch_nans`、`pca_compute`、`pca_project`、`pencil_sketch`

`perspective_transform`、`phase`、`phase_correlate`、`pixel_max`、`pixel_min`、`point_polygon_test`、`polar_to_cart`、`polylines`

`pow`、`project_points`、`pyr_down`、`pyr_up`、`quantize_colors`、`recover_pose`、`rect32_iou_above`、`remap`

`rgb_to_hsv`、`rgb_to_lab`、`rgb_to_ycrcb`、`rodrigues`、`scale_add`、`scharr`、`seamless_clone`、`sep_filter_2d`

`slic_superpixels`、`sobel`、`solve`、`solve_pnp`、`solve_pnp_ransac`、`sqrt`、`ssim`、`stylization`

`subtract`、`svd`、`threshold`、`transform`、`triangulate_points`、`umap_embed`、`undistort`、`undistort_points`

`warp_affine`、`warp_perspective`、`warp_polar`、`watershed`、`ycrcb_to_rgb`


### B 原 Python 组合（46）

`aruco_generate_marker`、`calc_back_project`、`calibration_matrix_values`、`check_range`、`clip_line`、`command`、`compare_hist`、`compute_correspond_epilines`

`compute_ecc`、`convexity_defects`、`create_hanning_window`、`decompose_projection_matrix`、`ellipse2poly`、`encode`、`estimate_affine_partial_2d`、`extract_channel`

`get_gabor_kernel`、`get_optimal_dft_size`、`get_optimal_new_camera_matrix`、`group_rectangles`、`have_image_reader`、`have_image_writer`、`hconcat`、`images_from_blob`

`insert_channel`、`invert_affine_transform`、`is_contour_convex`、`mean`、`merge`、`mix_channels`、`norm`、`read_optical_flow`

`reduce`、`reduce_arg_max`、`reduce_arg_min`、`repeat`、`reproject_image_to_3d`、`sampson_distance`、`sort`、`sort_idx`

`split`、`stereo_rectify`、`sum_elems`、`transpose`、`vconcat`、`write_optical_flow`


### C class（33）

`AKAZE`、`ANN_MLP`、`ArUcoDetector`、`BFMatcher`、`BRISK`、`BackgroundSubtractorKNN`、`BackgroundSubtractorMOG2`、`Boost`

`CascadeClassifier`、`DMatch`、`DTrees`、`EM`、`ExtraWorker`、`ExtraWorkerPool`、`FlannIndex`、`Frame`

`HOGDescriptor`、`KAZE`、`KNearest`、`KalmanBox`、`KalmanFilter`、`KeyPoint`、`MSER`、`NonFreeAlgorithmError`

`PipelineInspector`、`QRCodeDetector`、`RTrees`、`SIFT`、`SVM`、`StereoBM`、`StereoSGBM`、`Stitcher`

`Worker`


### C constant（163）

`ADAPTIVE_THRESH_GAUSSIAN_C`、`ADAPTIVE_THRESH_MEAN_C`、`BORDER_CONSTANT`、`BORDER_REFLECT`、`BORDER_REFLECT_101`、`BORDER_REPLICATE`、`BORDER_WRAP`、`CHAIN_APPROX_NONE`

`CHAIN_APPROX_SIMPLE`、`CMP_EQ`、`CMP_GE`、`CMP_GT`、`CMP_LE`、`CMP_LT`、`CMP_NE`、`COLORMAP_AUTUMN`

`COLORMAP_BONE`、`COLORMAP_CIVIDIS`、`COLORMAP_COOL`、`COLORMAP_DEEPGREEN`、`COLORMAP_HOT`、`COLORMAP_HSV`、`COLORMAP_INFERNO`、`COLORMAP_JET`

`COLORMAP_MAGMA`、`COLORMAP_OCEAN`、`COLORMAP_PARULA`、`COLORMAP_PINK`、`COLORMAP_PLASMA`、`COLORMAP_RAINBOW`、`COLORMAP_SPRING`、`COLORMAP_SUMMER`

`COLORMAP_TURBO`、`COLORMAP_TWILIGHT`、`COLORMAP_TWILIGHT_SHIFTED`、`COLORMAP_VIRIDIS`、`COLORMAP_WINTER`、`COLOR_BGR2BGRA`、`COLOR_BGR2GRAY`、`COLOR_BGR2HSV`

`COLOR_BGR2LAB`、`COLOR_BGR2RGB`、`COLOR_BGR2YCrCb`、`COLOR_BGRA2BGR`、`COLOR_BGRA2GRAY`、`COLOR_GRAY2RGB`、`COLOR_HLS2RGB`、`COLOR_HSV2BGR`

`COLOR_HSV2RGB`、`COLOR_LAB2BGR`、`COLOR_LAB2RGB`、`COLOR_RGB2BGR`、`COLOR_RGB2GRAY`、`COLOR_RGB2HLS`、`COLOR_RGB2HSV`、`COLOR_RGB2LAB`

`COLOR_RGB2RGBA`、`COLOR_RGB2XYZ`、`COLOR_RGB2YCrCb`、`COLOR_RGBA2GRAY`、`COLOR_RGBA2RGB`、`COLOR_XYZ2RGB`、`COLOR_YCrCb2BGR`、`COLOR_YCrCb2RGB`

`CONTOURS_MATCH_I1`、`CONTOURS_MATCH_I2`、`CONTOURS_MATCH_I3`、`DICT_4X4_50`、`DICT_5X5_100`、`DICT_6X6_250`、`DIST_C`、`DIST_HUBER`

`DIST_L1`、`DIST_L2`、`EVENT_LBUTTONDBLCLK`、`EVENT_LBUTTONDOWN`、`EVENT_LBUTTONUP`、`EVENT_MOUSEMOVE`、`EVENT_MOUSEWHEEL`、`EVENT_RBUTTONDOWN`

`EVENT_RBUTTONUP`、`FONT_BITMAP`、`FONT_HERSHEY_SIMPLEX`、`GC_BGD`、`GC_FGD`、`GC_PR_BGD`、`GC_PR_FGD`、`HISTCMP_BHATTACHARYYA`

`HISTCMP_CHISQR`、`HISTCMP_CORREL`、`HISTCMP_INTERSECT`、`IMREAD_COLOR`、`IMREAD_GRAYSCALE`、`IMREAD_UNCHANGED`、`INPAINT_NS`、`INPAINT_TELEA`

`INTER_CUBIC`、`INTER_LINEAR`、`INTER_NEAREST`、`LINE_8`、`LINE_AA`、`LMEDS`、`MARKER_CROSS`、`MARKER_DIAMOND`

`MARKER_SQUARE`、`MARKER_STAR`、`MARKER_TILTED_CROSS`、`MARKER_TRIANGLE_DOWN`、`MARKER_TRIANGLE_UP`、`MIXED_CLONE`、`MORPH_BLACKHAT`、`MORPH_CLOSE`

`MORPH_CROSS`、`MORPH_ELLIPSE`、`MORPH_GRADIENT`、`MORPH_HITMISS`、`MORPH_OPEN`、`MORPH_RECT`、`MORPH_TOPHAT`、`NORMAL_CLONE`

`NORM_INF`、`NORM_L1`、`NORM_L2`、`NORM_MINMAX`、`QT_CHECKBOX`、`QT_PUSH_BUTTON`、`RANSAC`、`REDUCE_AVG`

`REDUCE_MAX`、`REDUCE_MIN`、`REDUCE_SUM`、`RETR_CCOMP`、`RETR_EXTERNAL`、`RETR_LIST`、`RETR_TREE`、`ROTATE_180`

`ROTATE_90_CLOCKWISE`、`ROTATE_90_COUNTERCLOCKWISE`、`THRESH_BINARY`、`THRESH_BINARY_INV`、`THRESH_OTSU`、`THRESH_TOZERO`、`THRESH_TOZERO_INV`、`THRESH_TRIANGLE`

`THRESH_TRUNC`、`TM_CCOEFF`、`TM_CCOEFF_NORMED`、`TM_CCORR`、`TM_CCORR_NORMED`、`TM_SQDIFF`、`TM_SQDIFF_NORMED`、`WARP_INVERSE_MAP`

`WARP_POLAR_LINEAR`、`WARP_POLAR_LOG`、`WINDOW_AUTOSIZE`、`WINDOW_FULLSCREEN`、`WINDOW_NORMAL`、`WND_PROP_ASPECT_RATIO`、`WND_PROP_AUTOSIZE`、`WND_PROP_FULLSCREEN`

`WND_PROP_TOPMOST`、`WND_PROP_VISIBLE`、`__version__`


### C debug（8）

`capture_on`、`compare`、`diff_heatmap`、`export_case`、`inspect_detections`、`pipeline`、`tensor_view`、`verify_case`


### C gui（32）

`create_button`、`create_trackbar`、`current_ui_framework`、`destroy_all_windows`、`destroy_window`、`display_overlay`、`display_status_bar`、`enable_history`

`get_trackbar_pos`、`get_window_image_rect`、`get_window_property`、`imshow`、`load_window_parameters`、`move_window`、`named_window`、`poll_key`

`resize_window`、`save_window_parameters`、`select_roi`、`select_rois`、`serve`、`set_inspect`、`set_mouse_callback`、`set_trackbar_max`

`set_trackbar_min`、`set_trackbar_pos`、`set_window_property`、`set_window_title`、`start_window_thread`、`term_show`、`wait_key`、`wait_key_ex`


### C nonfree_api（3）

`algorithm_info`、`list_algorithms`、`nonfree_enabled`
