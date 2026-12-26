# OpenCV 5.1.0 Python API 完整归类清单（含 RattleCV 覆盖对照）

> 本文档由脚本直接从本机安装的 **OpenCV 5.1.0**（`opencv-python-headless`）反射提取生成，完整收录全部 **503 个顶层函数**、**187 个顶层类**，以及主要子模块下的全部公开函数与类（不含 1893 个常量/枚举）。
>
> **最新覆盖说明（`main` / 预发布 `v0.7.0`，截至 `op 211`）**：下表中的逐项映射记录了 `v0.6.0a2` 时的初始基线；当前 `main` 分支已将公开导出扩展至 **551 个符号**（312 个算子、33 个类、32 个 GUI 接口、8 个调试工具、163 个常量、3 个合规查询接口），全面覆盖了 OpenCV CPU 端核心数学/线代/DFT·DCT、`calib3d`（含 `calibrate_camera`/`fisheye`/`calibrate_hand_eye`/双目 `StereoSGBM`）、`features2d`/`flann`（`ORB`/`SIFT`/`AKAZE`/`KAZE`/`BRISK`/`MSER`/`FlannIndex`）、`video`（`Farneback`/`PyrLK`/`MeanShift`/`CamShift`/`ECC`/`KalmanFilter`/`MOG2`/`KNN`）、`photo`/`stitching`（`inpaint`/`fastNlMeans`/`seamlessClone`/`Stitcher`）、`ml`（`SVM`/`KNearest`/`DTrees`/`RTrees`/`Boost`/`ANN_MLP`/`EM`）、`objdetect`/`aruco`/`QRCode` 与 `imgcodecs`（PNG/JPEG/BMP/QOI/PNM/Multi-Page TIFF/OpenEXR/Lossless WebP）。完整实时清单请见机器可读登记表 [`python/rattlecv/_assets/algorithm_registry.json`](../python/rattlecv/_assets/algorithm_registry.json) 与 [`python/rattlecv/__init__.pyi`](../python/rattlecv/__init__.pyi)。

## 一、总体统计

| 维度 | 数量 | 说明 |
| --- | ---: | --- |
| 顶层公开符号总数 | 2614 | `dir(cv2)` 非下划线符号 |
| 顶层函数 | 503 | `cv2.<func>()` |
| 顶层类 | 187 | `cv2.<Class>` |
| 顶层常量 / 枚举 | 1893 | `BORDER_*`、`COLOR_*`、`INTER_*` 等 |
| 功能子模块 | 16 | `dnn`、`aruco`、`fisheye`、`flann`、`cuda` 等 |
| 功能子模块内函数与类 | 222 | 子模块公开可调用对象 |

## 二、顶层函数与类按功能归类

| 类别 | 函数数 | 类数 | 合计 |
| --- | ---: | ---: | ---: |
| 01. 核心数组、矩阵运算与线性代数（core） | 112 | 5 | 117 |
| 02. 图像处理：缩放、几何变换、滤波、颜色、阈值与形态学（imgproc） | 75 | 4 | 79 |
| 03. 图像绘制、轮廓与形状分析（imgproc） | 71 | 8 | 79 |
| 04. 相机标定、双目立体视觉与 3D 几何（calib3d / 3d） | 92 | 17 | 109 |
| 05. 局部特征检测、描述子与匹配（features2d / flann） | 20 | 21 | 41 |
| 06. 视频分析、光流与目标跟踪（video） | 21 | 19 | 40 |
| 07. 计算摄影、图像修复与全景拼接（photo / stitching） | 25 | 49 | 74 |
| 08. 图像与视频编解码 I/O（imgcodecs / videoio） | 21 | 5 | 26 |
| 09. GUI 窗口与交互（highgui） | 29 | 0 | 29 |
| 10. 传统目标检测、二维码与经典机器学习（objdetect / ml） | 10 | 23 | 33 |
| 11. 运行时、序列化、并行/硬件与 G-API（core / runtime） | 25 | 21 | 46 |
| 12. 深度学习推理与模型封装（dnn） | 2 | 15 | 17 |

### 01. 核心数组、矩阵运算与线性代数（core）（函数 112 · 类 5）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.add` | `rattlecv.add` (`vision::sat_add_simd_u8`, op 103) |
| `cv2.subtract` | `rattlecv.subtract` (`vision::saturating_sub_simd_u8`, op 71) |
| `cv2.min` / `cv2.max` | `rattlecv.pixel_min`, `rattlecv.pixel_max` (SIMD, op 104) |
| `cv2.absdiff` | `rattlecv.absdiff` (SIMD, op 79) |
| `cv2.bitwise_and/or/xor/not` | `rattlecv.bitwise_and/or/xor/not` (SIMD, op 80) |
| `cv2.inRange` | `rattlecv.in_range` (op 81) |
| `cv2.LUT` | `rattlecv.lut` (op 82) |
| `cv2.addWeighted` | `rattlecv.add_weighted` (op 83) |
| `cv2.countNonZero` | `rattlecv.count_non_zero` (op 84) |
| `cv2.minMaxLoc` | `rattlecv.min_max_loc` (op 85) |
| `cv2.meanStdDev` | `rattlecv.mean_std_dev` (op 105) |
| `cv2.convertScaleAbs` | `rattlecv.convert_scale_abs` (op 106) |
| `cv2.normalize` | `rattlecv.normalize` (op 107) |
| `cv2.findNonZero` | `rattlecv.find_non_zero` (op 108) |

**函数（112）：**

`CV_16BFC`, `CV_16FC`, `CV_16SC`, `CV_16UC`, `CV_32FC`, `CV_32SC`, `CV_32UC`, `CV_64FC`, `CV_64SC`, `CV_64UC`, `CV_8F_E4M3FNC`, `CV_8F_E4M3FNUZC`, `CV_8SC`, `CV_8UC`, `CV_BoolC`, `CV_MAKETYPE`, `FontFace_setBuiltinFont`, `LUT`, `Mahalanobis`, `PCABackProject`, `PCACompute`, `PCACompute2`, `PCAProject`, `PSNR`, `SVBackSubst`, `SVDecomp`, `absdiff`, `add`, `addWeighted`, `alphaComposite`, `batchDistance`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `broadcast`, `buildMST`, `calcBackProject`, `calcCovarMatrix`, `cartToPolar`, `checkRange`, `compare`, `completeSymm`, `concat`, `convertScaleAbs`, `copyTo`, `countNonZero`, `cubeRoot`, `dct`, `determinant`, `dft`, `divSpectrums`, `divide`, `eigen`, `eigenNonSymmetric`, `exp`, `extractChannel`, `fastAtan2`, `findNonZero`, `flatten`, `getOptimalDFTSize`, `hasNonZero`, `hconcat`, `idct`, `idft`, `inRange`, `insertChannel`, `invert`, `kmeans`, `linearAssignment`, `log`, `magnitude`, `max`, `mean`, `meanStdDev`, `merge`, `min`, `minMaxLoc`, `mixChannels`, `mulSpectrums`, `norm`, `normalize`, `patchNaNs`, `perspectiveTransform`, `phase`, `polarToCart`, `pow`, `reduce`, `reduceArgMax`, `reduceArgMin`, `repeat`, `reshape`, `scaleAdd`, `setIdentity`, `setUseExactNumpyDtypes`, `slice`, `solve`, `solveCubic`, `solveLP`, `solvePoly`, `sort`, `sortIdx`, `split`, `sqrt`, `squeeze`, `subtract`, `texpr`, `trace`, `transform`, `unsqueeze`, `useExactNumpyDtypes`, `vconcat`

**类（5）：**

`FontFace`, `MSTEdge`, `Mat`, `MatShape`, `ReduceParams`

### 02. 图像处理：缩放、几何变换、滤波、颜色、阈值与形态学（imgproc）（函数 75 · 类 4）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.Canny` | `rattlecv.canny` |
| `cv2.GaussianBlur` | `rattlecv.gaussian_blur_3x3` |
| `cv2.Sobel` | `rattlecv.sobel_mag_3x3` |
| `cv2.adaptiveThreshold` | `rattlecv.adaptive_threshold` |
| `cv2.blur` | `rattlecv.box_blur_3x3` |
| `cv2.boxFilter` | `rattlecv.box_blur_3x3` |
| `cv2.calcHist` | `rattlecv.calc_hist` |
| `cv2.copyMakeBorder` | `rattlecv.copy_make_border` |
| `cv2.createCLAHE` | `rattlecv.clahe` |
| `cv2.cvtColor` | `rgb_to_gray`, `rgb_to_hsv`, `hsv_to_rgb`, `nv12_to_rgb`, `swap_rb` |
| `cv2.cvtColorTwoPlane` | `rattlecv.nv12_to_rgb` |
| `cv2.dilate` | `rattlecv.dilate_3x3`, `dilate_5x5` (SIMD) |
| `cv2.equalizeHist` | `rattlecv.equalize_hist` |
| `cv2.erode` | `rattlecv.erode_3x3`, `erode_5x5` (SIMD) |
| `cv2.filter2D` | `rattlecv.conv3x3_i32` |
| `cv2.flip` | `rattlecv.flip` |
| `cv2.integral` | `rattlecv.integral` |
| `cv2.invertAffineTransform` | `vision::invert_affine_2x3_q16` (internal op 73) |
| `cv2.medianBlur` | `rattlecv.median_blur_3x3` |
| `cv2.morphologyEx` | `rattlecv.morphology_ex` (OPEN/CLOSE/GRADIENT) |
| `cv2.resize` | `rattlecv.resize` / `letterbox` |
| `cv2.rotate` | `rattlecv.rotate` |
| `cv2.threshold` | `rattlecv.threshold_binary` (SIMD), `otsu_threshold` |
| `cv2.warpAffine` | `rattlecv.warp_affine` |
| `cv2.warpPerspective` | `rattlecv.warp_perspective` |
| `cv2.Laplacian` | `rattlecv.laplacian` (op 109) |
| `cv2.Scharr` | `rattlecv.scharr` (op 110) |
| `cv2.remap` | `rattlecv.remap` (op 111) |
| `cv2.bilateralFilter` | `rattlecv.bilateral_filter` (op 112) |
| `cv2.matchTemplate` | `rattlecv.match_template` (op 113) |
| `cv2.goodFeaturesToTrack` | `rattlecv.good_features_to_track` (op 114) |
| `cv2.getRotationMatrix2D` | `rattlecv.get_rotation_matrix_2d` |
| `cv2.getAffineTransform` | `rattlecv.get_affine_transform` (op 122) |
| `cv2.getPerspectiveTransform` | `rattlecv.get_perspective_transform` (op 123) |
| `cv2.CLAHE` | `rattlecv.clahe` |
| `cv2.KalmanFilter` | `rattlecv.KalmanBox` / `tracker::Kalman1D` |

**函数（75）：**

`Canny`, `GaussianBlur`, `Laplacian`, `Scharr`, `Sobel`, `accumulate`, `accumulateProduct`, `accumulateSquare`, `accumulateWeighted`, `adaptiveThreshold`, `applyColorMap`, `bilateralFilter`, `blendLinear`, `blur`, `borderInterpolate`, `boxFilter`, `calcHist`, `compareHist`, `convertMaps`, `copyMakeBorder`, `cornerEigenValsAndVecs`, `cornerHarris`, `cornerMinEigenVal`, `cornerSubPix`, `createCLAHE`, `cvtColor`, `cvtColorTwoPlane`, `demosaicing`, `dilate`, `edgePreservingFilter`, `equalizeHist`, `erode`, `filter2D`, `filter2Dp`, `filterHomographyDecompByVisibleRefpoints`, `filterSpeckles`, `find4QuadCornerSubpix`, `findChessboardCorners`, `findChessboardCornersSB`, `findChessboardCornersSBWithMeta`, `flip`, `flipND`, `getAffineTransform`, `getDerivKernels`, `getGaborKernel`, `getGaussianKernel`, `getPerspectiveTransform`, `getRectSubPix`, `getRotationMatrix2D`, `getStructuringElement`, `goodFeaturesToTrack`, `goodFeaturesToTrackWithQuality`, `integral`, `integral2`, `integral3`, `invertAffineTransform`, `matchTemplate`, `medianBlur`, `morphologyEx`, `phaseCorrelate`, `phaseCorrelateIterative`, `preCornerDetect`, `remap`, `resize`, `rotate`, `sepFilter2D`, `spatialGradient`, `sqrBoxFilter`, `stackBlur`, `threshold`, `thresholdWithMask`, `warpAffine`, `warpFrame`, `warpPerspective`, `warpPolar`

**类（4）：**

`CLAHE`, `KalmanFilter`, `PyRotationWarper`, `WarperCreator`

### 03. 图像绘制、轮廓与形状分析（imgproc）（函数 71 · 类 8）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.connectedComponents` | `rattlecv.connected_components` |
| `cv2.connectedComponentsWithStats` | `rattlecv.connected_components_with_stats` |
| `cv2.findContours` / `cv2.drawContours` | `rattlecv.find_contours` (op 115), `rattlecv.draw_contours` |
| `cv2.convexHull` | `rattlecv.convex_hull` (op 116) |
| `cv2.contourArea` / `cv2.arcLength` / `cv2.boundingRect` / `cv2.moments` | `rattlecv.contour_area`, `arc_length`, `bounding_rect`, `moments` (op 117) |
| `cv2.pointPolygonTest` | `rattlecv.point_polygon_test` (op 118) |
| `cv2.approxPolyDP` | `rattlecv.approx_poly_dp` (op 119) |
| `cv2.fillPoly` / `cv2.polylines` | `rattlecv.fill_poly` (op 120), `rattlecv.polylines` |
| `cv2.distanceTransform` | `rattlecv.distance_transform` (op 121) |
| `cv2.rectangle` / `cv2.line` / `cv2.circle` / `cv2.putText` | `rattlecv.draw_rect/line/circle/text` (op 86–88, 100) |

**函数（71）：**

`HoughCircles`, `HoughCirclesWithAccumulator`, `HoughLines`, `HoughLinesP`, `HoughLinesPointSet`, `HoughLinesWithAccumulator`, `HuMoments`, `addText`, `approxPolyDP`, `approxPolyN`, `arcLength`, `arrowedLine`, `boundingRect`, `boxPoints`, `circle`, `clipLine`, `connectedComponents`, `connectedComponentsWithAlgorithm`, `connectedComponentsWithStats`, `connectedComponentsWithStatsWithAlgorithm`, `contourArea`, `convexHull`, `convexityDefects`, `createGeneralizedHoughBallard`, `createGeneralizedHoughGuil`, `createLineSegmentDetector`, `distanceTransform`, `distanceTransformWithLabels`, `drawChessboardCorners`, `drawContours`, `drawFrameAxes`, `drawKeypoints`, `drawMarker`, `drawMatches`, `drawMatchesKnn`, `ellipse`, `ellipse2Poly`, `fillConvexPoly`, `fillPoly`, `findCirclesGrid`, `findContours`, `findContoursLinkRuns`, `fitEllipse`, `fitEllipseAMS`, `fitEllipseDirect`, `fitLine`, `floodFill`, `getCPUFeaturesLine`, `getClosestEllipsePoints`, `getFontScaleFromHeight`, `getTextSize`, `grabCut`, `intersectConvexConvex`, `isContourConvex`, `line`, `matchShapes`, `minAreaRect`, `minEnclosingCircle`, `minEnclosingConvexPolygon`, `minEnclosingTriangle`, `moments`, `pointPolygonTest`, `polylines`, `putText`, `pyrDown`, `pyrMeanShiftFiltering`, `pyrUp`, `rectangle`, `rectangleIntersectionArea`, `rotatedRectangleIntersection`, `watershed`

**类（8）：**

`CirclesGridFinderParameters`, `GeneralizedHough`, `GeneralizedHoughBallard`, `GeneralizedHoughGuil`, `LineSegmentDetector`, `RotatedRect`, `Subdiv2D`, `segmentation_IntelligentScissorsMB`

### 04. 相机标定、双目立体视觉与 3D 几何（calib3d / 3d）（函数 92 · 类 17）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.projectPoints` | `vision::project_pinhole` (Rattle internal) |
| `cv2.transpose` | `vision::mat_transpose` (Rattle internal) |
| `cv2.undistort` | `rattlecv.undistort` |
| `cv2.undistortPoints` | `rattlecv.undistort_points` |
| `cv2.estimateAffine2D` | `rattlecv.estimate_affine_2d` (RANSAC, op 122) |
| `cv2.findHomography` | `rattlecv.find_homography` (RANSAC + DLT, op 123) |

**函数（92）：**

`Octree_createWithDepth`, `Octree_createWithResolution`, `RQDecomp3x3`, `RgbdNormals_create`, `Rodrigues`, `StereoBM_create`, `StereoSGBM_create`, `approxEnclosingSphere3D`, `boundingBox3D`, `calibrateCamera`, `calibrateCameraExtended`, `calibrateCameraRO`, `calibrateCameraROExtended`, `calibrateHandEye`, `calibrateMultiview`, `calibrateMultiviewExtended`, `calibrateRobotWorldHandEye`, `calibrationMatrixValues`, `checkChessboard`, `composeRT`, `computeCorrespondEpilines`, `convertPointsFromHomogeneous`, `convertPointsToHomogeneous`, `correctMatches`, `createCalibrateDebevec`, `createCalibrateRobertson`, `createMeshBPA`, `decodeGaussianSplats`, `decodeGaussianSplatsPacked`, `decomposeEssentialMat`, `decomposeHomographyMat`, `decomposeProjectionMatrix`, `depthTo3d`, `depthTo3dSparse`, `estimateAffine2D`, `estimateAffine3D`, `estimateAffinePartial2D`, `estimateChessboardSharpness`, `estimateTranslation2D`, `estimateTranslation3D`, `findEssentialMat`, `findFundamentalMat`, `findHomography`, `findPlanes`, `getDefaultNewCameraMatrix`, `getGaussianSplatPlyPropNames`, `getOptimalNewCameraMatrix`, `getValidDisparityROI`, `initCameraMatrix2D`, `initInverseRectificationMap`, `initUndistortRectifyMap`, `loadGaussianSplats`, `loadMesh`, `loadPointCloud`, `matMulDeriv`, `mulTransposed`, `multiply`, `normalEstimate`, `orientNormals`, `orientNormalsConsistent`, `orientedBoundingBox3D`, `projectPoints`, `projectPointsSepJ`, `recoverPose`, `registerCameras`, `registerCamerasExtended`, `registerDepth`, `reprojectImageTo3D`, `rescaleDepth`, `sampsonDistance`, `saveMesh`, `savePointCloud`, `solveP3P`, `solvePnP`, `solvePnPGeneric`, `solvePnPRansac`, `solvePnPRefineLM`, `solvePnPRefineVVS`, `stereoCalibrate`, `stereoCalibrateExtended`, `stereoRectify`, `stereoRectifyUncalibrated`, `transpose`, `transposeND`, `triangleRasterize`, `triangleRasterizeColor`, `triangleRasterizeDepth`, `triangulatePoints`, `undistort`, `undistortImagePoints`, `undistortPoints`, `validateDisparity`

**类（17）：**

`CalibrateCRF`, `CalibrateDebevec`, `CalibrateRobertson`, `Octree`, `Odometry`, `OdometryFrame`, `OdometrySettings`, `RgbdNormals`, `StereoBM`, `StereoMatcher`, `StereoSGBM`, `TriangleRasterizeSettings`, `UsacParams`, `Volume`, `VolumeSettings`, `slam_OdometryParams`, `slam_VisualOdometry`

### 05. 局部特征检测、描述子与匹配（features2d / flann）（函数 20 · 类 21）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.BFMatcher_create` | `rattlecv.match_hamming` |
| `cv2.FastFeatureDetector_create` | `rattlecv.fast_corners` (FAST-9) |
| `cv2.ORB_create` | `rattlecv.orb_descriptors` / `brief_descriptors` |
| `cv2.BFMatcher` | `rattlecv.match_hamming` |
| `cv2.FastFeatureDetector` | `rattlecv.fast_corners` (FAST-9) |
| `cv2.ORB` | `rattlecv.orb_descriptors` / `brief_descriptors` |

**函数（20）：**

`ALIKED_create`, `ANNIndex_create`, `AffineFeature_create`, `BFMatcher_create`, `DISK_create`, `DISK_createFromMemory`, `DescriptorMatcher_create`, `FastFeatureDetector_create`, `FlannBasedMatcher_create`, `GFTTDetector_create`, `KeyPoint_convert`, `KeyPoint_overlap`, `LightGlueMatcher_create`, `LightGlueMatcher_createFromMemory`, `MSER_create`, `ORB_create`, `SIFT_create`, `SimpleBlobDetector_create`, `XFeat_create`, `XFeat_createFromMemory`

**类（21）：**

`ALIKED`, `ALIKED_Params`, `ANNIndex`, `AffineFeature`, `BFMatcher`, `DISK`, `DMatch`, `DescriptorMatcher`, `FastFeatureDetector`, `Feature2D`, `FlannBasedMatcher`, `GFTTDetector`, `KeyPoint`, `LightGlueMatcher`, `MSER`, `ORB`, `SIFT`, `SimpleBlobDetector`, `SimpleBlobDetector_Params`, `XFeat`, `flann_Index`

### 06. 视频分析、光流与目标跟踪（video）（函数 21 · 类 19）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.calcOpticalFlowPyrLK` | `rattlecv.optical_flow_lk` (single-scale Q4 LK) / `optical_flow_bm` |

**函数（21）：**

`CamShift`, `DISOpticalFlow_create`, `FarnebackOpticalFlow_create`, `SparsePyrLKOpticalFlow_create`, `TrackerDaSiamRPN_create`, `TrackerMIL_create`, `TrackerNano_create`, `TrackerVit_create`, `VariationalRefinement_create`, `buildOpticalFlowPyramid`, `calcOpticalFlowFarneback`, `calcOpticalFlowPyrLK`, `computeECC`, `createBackgroundSubtractorKNN`, `createBackgroundSubtractorMOG2`, `findTransformECC`, `findTransformECCMultiScale`, `findTransformECCWithMask`, `meanShift`, `readOpticalFlow`, `writeOpticalFlow`

**类（19）：**

`BackgroundSubtractor`, `BackgroundSubtractorKNN`, `BackgroundSubtractorMOG2`, `DISOpticalFlow`, `DenseOpticalFlow`, `ECCParameters`, `FarnebackOpticalFlow`, `SparseOpticalFlow`, `SparsePyrLKOpticalFlow`, `Tracker`, `TrackerDaSiamRPN`, `TrackerDaSiamRPN_Params`, `TrackerMIL`, `TrackerMIL_Params`, `TrackerNano`, `TrackerNano_Params`, `TrackerVit`, `TrackerVit_Params`, `VariationalRefinement`

### 07. 计算摄影、图像修复与全景拼接（photo / stitching）（函数 25 · 类 49）

**函数（25）：**

`Stitcher_create`, `colorChange`, `correctChromaticAberration`, `createAlignMTB`, `createMergeDebevec`, `createMergeMertens`, `createMergeRobertson`, `createTonemap`, `createTonemapDrago`, `createTonemapMantiuk`, `createTonemapReinhard`, `decolor`, `denoise_TVL1`, `detailEnhance`, `fastNlMeansDenoising`, `fastNlMeansDenoisingColored`, `fastNlMeansDenoisingColoredMulti`, `fastNlMeansDenoisingMulti`, `illuminationChange`, `inpaint`, `loadChromaticAberrationParams`, `pencilSketch`, `seamlessClone`, `stylization`, `textureFlattening`

**类（49）：**

`AlignExposures`, `AlignMTB`, `MergeDebevec`, `MergeExposures`, `MergeMertens`, `MergeRobertson`, `Stitcher`, `Tonemap`, `TonemapDrago`, `TonemapMantiuk`, `TonemapReinhard`, `detail_AffineBasedEstimator`, `detail_AffineBestOf2NearestMatcher`, `detail_BestOf2NearestMatcher`, `detail_BestOf2NearestRangeMatcher`, `detail_Blender`, `detail_BlocksChannelsCompensator`, `detail_BlocksCompensator`, `detail_BlocksGainCompensator`, `detail_BundleAdjusterAffine`, `detail_BundleAdjusterAffinePartial`, `detail_BundleAdjusterBase`, `detail_BundleAdjusterRay`, `detail_BundleAdjusterReproj`, `detail_CameraParams`, `detail_ChannelsCompensator`, `detail_DpSeamFinder`, `detail_Estimator`, `detail_ExposureCompensator`, `detail_FeatherBlender`, `detail_FeaturesMatcher`, `detail_GainCompensator`, `detail_GraphCutSeamFinder`, `detail_HomographyBasedEstimator`, `detail_ImageFeatures`, `detail_LightGlueFeaturesMatcher`, `detail_MatchesInfo`, `detail_MultiBandBlender`, `detail_NoBundleAdjuster`, `detail_NoExposureCompensator`, `detail_NoSeamFinder`, `detail_PairwiseSeamFinder`, `detail_PoseGraph`, `detail_ProjectorBase`, `detail_SeamFinder`, `detail_SphericalProjector`, `detail_Timelapser`, `detail_TimelapserCrop`, `detail_VoronoiSeamFinder`

### 08. 图像与视频编解码 I/O（imgcodecs / videoio）（函数 21 · 类 5）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.imdecode` | `decode_pnm`, `decode_bmp`, `decode_qoi` |
| `cv2.imencode` | `encode_pnm`, `encode_bmp`, `encode_qoi` |
| `cv2.imread` | `decode_pnm`, `decode_bmp`, `decode_qoi` (lightweight subset) |
| `cv2.imwrite` | `encode_pnm`, `encode_bmp`, `encode_qoi` (lightweight subset) |

**函数（21）：**

`VideoCapture_waitAny`, `VideoWriter_fourcc`, `haveImageReader`, `haveImageWriter`, `imcount`, `imdecode`, `imdecodeWithMetadata`, `imdecodeanimation`, `imdecodemulti`, `imencode`, `imencodeWithMetadata`, `imencodeanimation`, `imencodemulti`, `imread`, `imreadWithMetadata`, `imreadanimation`, `imreadmulti`, `imwrite`, `imwriteWithMetadata`, `imwriteanimation`, `imwritemulti`

**类（5）：**

`Animation`, `IStreamReader`, `VideoCapture`, `VideoDeviceInfo`, `VideoWriter`

### 09. GUI 窗口与交互（highgui）（函数 29 · 类 0）

**函数（29）：**

`createButton`, `createHanningWindow`, `createTrackbar`, `currentUIFramework`, `destroyAllWindows`, `destroyWindow`, `displayOverlay`, `displayStatusBar`, `getTrackbarPos`, `getWindowImageRect`, `getWindowProperty`, `imshow`, `loadWindowParameters`, `moveWindow`, `namedWindow`, `pollKey`, `resizeWindow`, `saveWindowParameters`, `selectROI`, `selectROIs`, `setMouseCallback`, `setTrackbarMax`, `setTrackbarMin`, `setTrackbarPos`, `setWindowProperty`, `setWindowTitle`, `startWindowThread`, `waitKey`, `waitKeyEx`

### 10. 传统目标检测、二维码与经典机器学习（objdetect / ml）（函数 10 · 类 23）

**RattleCV v0.6.0a2 已覆盖 / 对应实现：**

| OpenCV API | RattleCV 对应实现 |
| --- | --- |
| `cv2.gemm` | `vision::mat_mul` (Rattle internal) |

**函数（10）：**

`EMD`, `FaceDetectorYN_create`, `FaceRecognizerSF_create`, `QRCodeEncoder_create`, `estimateMedianSpacing`, `finiteMask`, `gemm`, `removeRadiusOutliers`, `removeStatisticalOutliers`, `sumElems`

**类（23）：**

`FaceDetectorYN`, `FaceRecognizerSF`, `GraphicalCodeDetector`, `QRCodeDetector`, `QRCodeDetectorAruco`, `QRCodeDetectorAruco_Params`, `QRCodeEncoder`, `QRCodeEncoder_Params`, `aruco_ArucoDetector`, `aruco_Board`, `aruco_CharucoBoard`, `aruco_CharucoDetector`, `aruco_CharucoParameters`, `aruco_DetectorParameters`, `aruco_Dictionary`, `aruco_GridBoard`, `aruco_RefineParameters`, `barcode_BarcodeDetector`, `ccm_ColorCorrectionModel`, `cuda_HostMem`, `mcc_CChecker`, `mcc_CCheckerDetector`, `mcc_DetectorParametersMCC`

### 11. 运行时、序列化、并行/硬件与 G-API（core / runtime）（函数 25 · 类 21）

**函数（25）：**

`UMat_context`, `UMat_queue`, `bootstrap`, `checkHardwareSupport`, `getBuildInformation`, `getCPUTickCount`, `getDefaultAlgorithmHint`, `getHardwareFeatureName`, `getNumThreads`, `getNumberOfCPUs`, `getThreadNum`, `getTickCount`, `getTickFrequency`, `getVersionMajor`, `getVersionMinor`, `getVersionRevision`, `getVersionString`, `randShuffle`, `randn`, `randu`, `redirectError`, `setNumThreads`, `setRNGSeed`, `setUseOptimized`, `useOptimized`

**类（21）：**

`Algorithm`, `AsyncArray`, `FileNode`, `FileStorage`, `TickMeter`, `UMat`, `cuda_BufferPool`, `cuda_DeviceInfo`, `cuda_Event`, `cuda_GpuData`, `cuda_GpuMat`, `cuda_GpuMatND`, `cuda_GpuMat_Allocator`, `cuda_Stream`, `cuda_TargetArchs`, `error`, `ocl_Device`, `ocl_OpenCLExecutionContext`, `utils_ClassWithKeywordProperties`, `utils_nested_ExportClassName`, `utils_nested_ExportClassName_Params`

### 12. 深度学习推理与模型封装（dnn）（函数 2 · 类 15）

**函数（2）：**

`dnn_registerLayer`, `dnn_unregisterLayer`

**类（15）：**

`dnn_ClassificationModel`, `dnn_DetectionModel`, `dnn_DictValue`, `dnn_Image2BlobParams`, `dnn_KeypointsModel`, `dnn_Layer`, `dnn_LayerInfo`, `dnn_Model`, `dnn_Net`, `dnn_SegmentationModel`, `dnn_TextDetectionModel`, `dnn_TextDetectionModel_DB`, `dnn_TextDetectionModel_EAST`, `dnn_TextRecognitionModel`, `dnn_Tokenizer`

## 三、子模块（`cv2.<submodule>`）完整函数与类

| 子模块 | 函数数 | 类数 | 说明 |
| --- | ---: | ---: | --- |
| `cv2.aruco` | 8 | 9 | ArUco / ChArUco 视觉标定板检测与姿态估计 |
| `cv2.barcode` | 0 | 1 | 条形码检测与解码 |
| `cv2.ccm` | 1 | 1 | 颜色校正矩阵（Color Correction Model） |
| `cv2.cuda` | 29 | 9 | CUDA GPU 加速接口与设备管理 |
| `cv2.detail` | 24 | 38 | 全景拼接内部底层组件（匹配、束调整、融合、接缝查找） |
| `cv2.dnn` | 23 | 15 | 深度学习网络加载与推理引擎（ONNX/Caffe/TF）+ NMS |
| `cv2.fisheye` | 11 | 0 | 鱼眼相机标定与去畸变 |
| `cv2.flann` | 0 | 1 | 快速近似最近邻检索（FLANN） |
| `cv2.ipp` | 5 | 0 | Intel IPP 加速开关与状态 |
| `cv2.mcc` | 2 | 3 | Macbeth 色卡检测（ColorChecker） |
| `cv2.ocl` | 7 | 2 | OpenCL 异构计算设备与开关 |
| `cv2.parallel` | 1 | 0 | 多线程并行后端配置（TBB/OpenMP/pthreads） |
| `cv2.segmentation` | 0 | 1 | 智能剪刀等交互式分割工具 |
| `cv2.slam` | 1 | 2 | 视觉 SLAM / 里程计相关组件（OpenCV 5.x） |
| `cv2.videoio_registry` | 13 | 0 | 视频 I/O 后端注册表查询 |
| `cv2.viz3d` | 15 | 0 | 3D 可视化辅助接口 |

### `cv2.aruco`（函数 8 · 类 9）

**函数（8）：**

`Dictionary_getBitsFromByteList`, `Dictionary_getByteListFromBits`, `drawDetectedCornersCharuco`, `drawDetectedDiamonds`, `drawDetectedMarkers`, `extendDictionary`, `generateImageMarker`, `getPredefinedDictionary`

**类（9）：**

`ArucoDetector`, `Board`, `CharucoBoard`, `CharucoDetector`, `CharucoParameters`, `DetectorParameters`, `Dictionary`, `GridBoard`, `RefineParameters`

### `cv2.barcode`（函数 0 · 类 1）

**类（1）：**

`BarcodeDetector`

### `cv2.ccm`（函数 1 · 类 1）

**函数（1）：**

`gammaCorrection`

**类（1）：**

`ColorCorrectionModel`

### `cv2.cuda`（函数 29 · 类 9）

**函数（29）：**

`Event_elapsedTime`, `GpuMat_defaultAllocator`, `GpuMat_getStdAllocator`, `GpuMat_setDefaultAllocator`, `Stream_Null`, `TargetArchs_has`, `TargetArchs_hasBin`, `TargetArchs_hasEqualOrGreater`, `TargetArchs_hasEqualOrGreaterBin`, `TargetArchs_hasEqualOrGreaterPtx`, `TargetArchs_hasEqualOrLessPtx`, `TargetArchs_hasPtx`, `createContinuous`, `createGpuMatFromCudaMemory`, `ensureSizeIsEnough`, `fastNlMeansDenoising`, `fastNlMeansDenoisingColored`, `getCudaEnabledDeviceCount`, `getDevice`, `nonLocalMeans`, `printCudaDeviceInfo`, `printShortCudaDeviceInfo`, `registerPageLocked`, `resetDevice`, `setBufferPoolConfig`, `setBufferPoolUsage`, `setDevice`, `unregisterPageLocked`, `wrapStream`

**类（9）：**

`BufferPool`, `DeviceInfo`, `Event`, `GpuData`, `GpuMat`, `GpuMatND`, `HostMem`, `Stream`, `TargetArchs`

### `cv2.detail`（函数 24 · 类 38）

**函数（24）：**

`BestOf2NearestMatcher_create`, `Blender_createDefault`, `ExposureCompensator_createDefault`, `SeamFinder_createDefault`, `Timelapser_createDefault`, `calibrateRotatingCamera`, `computeImageFeatures`, `computeImageFeatures2`, `createLaplacePyr`, `createLaplacePyrGpu`, `createWeightMap`, `focalsFromHomography`, `leaveBiggestComponent`, `matchesGraphAsString`, `normalizeUsingWeightMap`, `overlapRoi`, `restoreImageFromLaplacePyr`, `restoreImageFromLaplacePyrGpu`, `resultRoi`, `resultRoiIntersection`, `resultTl`, `selectRandomSubset`, `stitchingLogLevel`, `waveCorrect`

**类（38）：**

`AffineBasedEstimator`, `AffineBestOf2NearestMatcher`, `BestOf2NearestMatcher`, `BestOf2NearestRangeMatcher`, `Blender`, `BlocksChannelsCompensator`, `BlocksCompensator`, `BlocksGainCompensator`, `BundleAdjusterAffine`, `BundleAdjusterAffinePartial`, `BundleAdjusterBase`, `BundleAdjusterRay`, `BundleAdjusterReproj`, `CameraParams`, `ChannelsCompensator`, `DpSeamFinder`, `Estimator`, `ExposureCompensator`, `FeatherBlender`, `FeaturesMatcher`, `GainCompensator`, `GraphCutSeamFinder`, `HomographyBasedEstimator`, `ImageFeatures`, `LightGlueFeaturesMatcher`, `MatchesInfo`, `MultiBandBlender`, `NoBundleAdjuster`, `NoExposureCompensator`, `NoSeamFinder`, `PairwiseSeamFinder`, `PoseGraph`, `ProjectorBase`, `SeamFinder`, `SphericalProjector`, `Timelapser`, `TimelapserCrop`, `VoronoiSeamFinder`

### `cv2.dnn`（函数 23 · 类 15）

**RattleCV v0.6.0a2 已覆盖：** `cv2.dnn.NMSBoxes` → `rattlecv.nms`, `detect`, `adaptive_detect`；`cv2.dnn.NMSBoxesBatched` → `rattlecv.nms`, `detect`, `adaptive_detect`；`cv2.dnn.softNMSBoxes` → `rattlecv.soft_nms_score`

**函数（23）：**

`NMSBoxes`, `NMSBoxesBatched`, `NMSBoxesRotated`, `Net_readFromModelOptimizer`, `Tokenizer_load`, `blobFromImage`, `blobFromImageWithParams`, `blobFromImages`, `blobFromImagesWithParams`, `getAvailableTargets`, `getInferenceEngineBackendType`, `getInferenceEngineCPUType`, `getInferenceEngineVPUType`, `imagesFromBlob`, `readNet`, `readNetFromModelOptimizer`, `readNetFromONNX`, `readNetFromTFLite`, `readTensorFromONNX`, `releaseHDDLPlugin`, `resetMyriadDevice`, `setInferenceEngineBackendType`, `softNMSBoxes`

**类（15）：**

`ClassificationModel`, `DetectionModel`, `DictValue`, `Image2BlobParams`, `KeypointsModel`, `Layer`, `LayerInfo`, `Model`, `Net`, `SegmentationModel`, `TextDetectionModel`, `TextDetectionModel_DB`, `TextDetectionModel_EAST`, `TextRecognitionModel`, `Tokenizer`

### `cv2.fisheye`（函数 11 · 类 0）

**函数（11）：**

`calibrate`, `distortPoints`, `estimateNewCameraMatrixForUndistortRectify`, `initUndistortRectifyMap`, `projectPoints`, `solvePnP`, `solvePnPRansac`, `stereoCalibrate`, `stereoRectify`, `undistortImage`, `undistortPoints`

### `cv2.flann`（函数 0 · 类 1）

**类（1）：**

`Index`

### `cv2.ipp`（函数 5 · 类 0）

**函数（5）：**

`getIppVersion`, `setUseIPP`, `setUseIPP_NotExact`, `useIPP`, `useIPP_NotExact`

### `cv2.mcc`（函数 2 · 类 3）

**函数（2）：**

`CCheckerDetector_create`, `CChecker_create`

**类（3）：**

`CChecker`, `CCheckerDetector`, `DetectorParametersMCC`

### `cv2.ocl`（函数 7 · 类 2）

**函数（7）：**

`Device_getDefault`, `finish`, `haveAmdBlas`, `haveAmdFft`, `haveOpenCL`, `setUseOpenCL`, `useOpenCL`

**类（2）：**

`Device`, `OpenCLExecutionContext`

### `cv2.parallel`（函数 1 · 类 0）

**函数（1）：**

`setParallelForBackend`

### `cv2.segmentation`（函数 0 · 类 1）

**类（1）：**

`IntelligentScissorsMB`

### `cv2.slam`（函数 1 · 类 2）

**函数（1）：**

`VisualOdometry_create`

**类（2）：**

`OdometryParams`, `VisualOdometry`

### `cv2.videoio_registry`（函数 13 · 类 0）

**函数（13）：**

`enumerateDevices`, `getBackendName`, `getBackends`, `getCameraBackendPluginVersion`, `getCameraBackends`, `getStreamBackendPluginVersion`, `getStreamBackends`, `getStreamBufferedBackendPluginVersion`, `getStreamBufferedBackends`, `getWriterBackendPluginVersion`, `getWriterBackends`, `hasBackend`, `isBackendBuiltIn`

### `cv2.viz3d`（函数 15 · 类 0）

**函数（15）：**

`destroyObject`, `setGridVisible`, `setObjectPosition`, `setObjectRotation`, `setPerspective`, `setSky`, `setSun`, `showBox`, `showGaussianSplats`, `showLines`, `showMesh2`, `showPlane`, `showPoints`, `showRGBD`, `showSphere`
