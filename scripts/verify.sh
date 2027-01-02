#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
root=$(cd "${RATTLE_ROOT:?Set RATTLE_ROOT to the inner rattle directory}" && pwd)
[[ -x "$root/build/rattle" && -f "$root/MODULE.bazel" && -f "$root/bazel/rules.bzl" ]] || {
    echo 'Expected a Rattle workspace with build/rattle' >&2
    exit 1
}
opts=("--override_module=rattle=$root" "--jobs=${JOBS:-2}")
if [[ -n ${RATTLECV_CACHE:-} ]]; then
    mkdir -p "$RATTLECV_CACHE"
    cache=$(cd "$RATTLECV_CACHE" && pwd)
    opts+=("--repository_cache=$cache/repos" "--disk_cache=$cache/actions")
fi
case ${1:-} in
    ""|--negative|--negative-only|--nonfree) ;;
    *) echo "Unexpected option: $1" >&2; exit 2 ;;
esac
if [[ ${1:-} == --nonfree ]]; then
    bazel build "${opts[@]}" --//nonfree:enable_nonfree=true //nonfree:cvnonfree
    bin="bazel-bin/nonfree/cvnonfree"
    [[ -x "$bin" ]] || { echo "Missing verified executable: $bin" >&2; exit 1; }
    file "$bin" | grep -Eq 'ELF 64-bit.*x86-64.*static-pie' || {
        echo "Expected static-pie x86-64 ELF for $bin: $(file "$bin")" >&2
        exit 1
    }
    echo "Verified optional nonfree executable (//nonfree:cvnonfree)."
    exit 0
fi
if [[ ${1:-} != --negative-only ]]; then
    tests=( //rattlecv:suite //sort:suite //metrics:suite //vision:suite //tracker:suite //cli:cvpipe //extra_cli:cvextra //gui_cli:cvgui )
    if [[ -n ${RATTLECV_DIFF_BASE:-} ]]; then
        selected=$(python3 scripts/affected_tests.py "$RATTLECV_DIFF_BASE" "$root" "${tests[@]}")
        if [[ -n $selected ]]; then mapfile -t tests <<< "$selected"; fi
    fi
    printf 'Testing %s\n' "${tests[@]}"
    bazel test "${opts[@]}" --nocache_test_results --test_output=all "${tests[@]}"
    bazel build "${opts[@]}" //rattlecv:rattlecv //sort:ranking //pipeline:pipeline //metrics:metrics //vision:vision //tracker:tracker //cli:cvpipe //extra_cli:cvextra //gui_cli:cvgui

    # Verify Step 2 (MIR / AnTT type-checked .typing theorem) and Step 3 (x86 bytes / verified static-pie ELF) artifacts.
    for theorem in \
        bazel-bin/rattlecv/rattlecv.typing \
        bazel-bin/sort/ranking.typing \
        bazel-bin/pipeline/pipeline.typing \
        bazel-bin/metrics/metrics.typing \
        bazel-bin/vision/vision.typing \
        bazel-bin/tracker/tracker.typing; do
        [[ -s "$theorem" ]] || {
            echo "Missing or empty AnTT MIR theorem artifact: $theorem" >&2
            exit 1
        }
    done
    for pair in "cli/cvpipe" "extra_cli/cvextra" "gui_cli/cvgui"; do
        bin="bazel-bin/$pair"
        verdict="bazel-bin/$pair.verdict"
        [[ -x "$bin" ]] || {
            echo "Missing verified executable: $bin" >&2
            exit 1
        }
        [[ ! -e "$bin.unproved" ]] || {
            echo "Unexpected unproved executable artifact: $bin.unproved" >&2
            exit 1
        }
        if [[ -s "$verdict" ]]; then
            cmp -s "$bin" "$verdict" || {
                echo "Published executable does not match verified verdict bytes: $bin" >&2
                exit 1
            }
        fi
        file "$bin" | grep -Eq 'ELF 64-bit.*x86-64.*static-pie' || {
            echo "Expected static-pie x86-64 ELF for $bin: $(file "$bin")" >&2
            exit 1
        }
    done
    echo "Verified MIR theorems and x86-64 verdict executables (cvpipe, cvextra, cvgui)."
fi

# Optional negative controls. Each build must fail at the intended proof goal.
if [[ ${1:-} == --negative || ${1:-} == --negative-only ]]; then
    shard=${NEGATIVE_SHARD:-0}
    shards=${NEGATIVE_SHARDS:-1}
    [[ $shard =~ ^[0-9]+$ && $shards =~ ^[1-9][0-9]*$ ]] && (( shard < shards )) || exit 2
    index=0
    count=0
    stage=$(mktemp -d rattlecv_check_XXXXXXXX)
    trap 'rm -rf -- "$stage"' EXIT
    cp -R rattlecv sort pipeline metrics vision tracker "$stage/"
    reject() {
        local label=$1 edit=$2 diagnostic=$3 module=${4:-rattlecv} target=${5:-rattlecv} rc=0
        local file=${6:-src/lib.rt}
        index=$((index + 1))
        if (( (index - 1) % shards != shard )); then return 0; fi
        count=$((count + 1))
        sed "$edit" "$repo/$module/$file" > "$stage/$module/$file"
        local changes
        changes=$(git diff --no-index --numstat -- "$repo/$module/$file" "$stage/$module/$file" || test "$?" = 1)
        if [[ $changes != $'1\t1\t'* ]]; then
            echo "Negative control must replace exactly one line: $label ($changes)" >&2
            exit 1
        fi
        bazel build "${opts[@]}" --nokeep_going "//$stage/$module:$target" > "$stage/report" 2>&1 || rc=$?
        local matched=0
        if [[ $diagnostic == theorem:* ]]; then
            python3 scripts/check_theorem_rejection.py "$stage/report" "$stage/$module/proofs/Lib.antt" "${diagnostic#theorem:}" && matched=1
        elif grep -Eq "$diagnostic" "$stage/report"; then
            matched=1
        fi
        if [[ $rc != 1 || $matched != 1 ]]; then
            cat "$stage/report" >&2
            exit 1
        fi
        cp "$repo/$module/$file" "$stage/$module/$file"
        echo "Expected rejection: $label"
    }
    reject invalid_rect 's/if x1 < x2/if x1 <= x2/' 'goal invariant_of-result'
    reject wrong_area '0,/w \* h/s//w + h/' 'goal returns,.*result = w.result \+ h.result'
    reject underflow 's/if lo < hi { (hi - lo) as u64 } else { 0 }/(hi - lo) as u64/' 'goal overflow_sub-result'
    reject inclusive_iou 's/ > u \*/ >= u */' 'goal returns,.*ltb'
    reject classless 's/a.class_id == b.class_id \&\& above/above/' 'goal returns,.*specs.clash'
    reject ties 's/score < xs/score <= xs/' 'goal returns-then-score-score'
    reject stalled_loop 's/j += 1;/j += 0;/' 'goal loop-j-smaller'
    reject inverted_mask 's/keep\[i\] = value;/keep[i] = !value;/' 'expected type .*Decision.*not known.accepted-value.result'
    reject unstable 's/prev] >= scores/prev] > scores/' 'grind|goal loop-j-preserved' sort ranking
    reject cutoff_equality 's/] < minimum/] <= minimum/' 'grind|goal returns' sort ranking
    reject wrong_index 's/out.push(ids[[]i[]]);/out.push(0usize);/' 'compact-loop-i-preserved|grind' pipeline pipeline
    reject inclusive_giou 's/num \* (q as u128) > den \* (p as u128)/num * (q as u128) >= den * (p as u128)/' 'goal returns' metrics metrics
    reject inclusive_diou 's/lhs > rhs/lhs >= rhs/' 'goal returns|diou_gt|ltb|grind' metrics metrics
    reject wrong_adaptive_threshold '/fn adaptive_classify_code(/,/^}/s/q128 > (u_hi/q128 >= (u_hi/' 'goal returns' metrics metrics
    reject wrong_soft_class '/fn soft_nms_score(/,/^}/s/kept.class_id == cand.class_id/kept.class_id != cand.class_id/' 'goal returns' metrics metrics
    reject wrong_soft_nms 's/(score as u64) \* (u - i)/(score as u64) * u/' 'goal returns' metrics metrics
    reject wrong_bilinear 's/wx0 \* (p00 as u64) + wx1 \* (p01 as u64)/wx0 * (p00 as u64)/' 'goal returns' vision vision
    reject wrong_nearest_pixel '/fn resize_nearest_gray(/,/^}/s/dst\[d_idx\] = src\[s_idx\];/dst[d_idx] = src[0];/' 'h\.element-src\.value ≡ get_or h\.args\.src\.now' vision vision
    reject swapped_bilinear_pixels '/fn resize_bilinear_gray(/,/^}/s/src\[i00\], src\[i01\]/src[i01], src[i00]/' 'h\.bilinear_q8-dst\.result ≡' vision vision
    reject wrong_border_value 's/dst\[d_idx\] = value;/dst[d_idx] = 0;/' 'border_const|goal|grind|expected' vision vision
    reject wrong_rgb_gray 's/77 \* (r as u32) + 150/77 * (r as u32) + 100/' 'goal returns' vision vision
    reject wrong_swap_rb 's/dst\[base\] = src\[base + 2\];/dst[base] = src[base];/' 'SwapRB|swap_rb|goal|grind|expected' vision vision
    reject wrong_box_blur 's/(sum \/ 9) as u8/(sum \/ 8) as u8/' 'box3x3_inner|goal returns|grind' vision vision
    reject wrong_erode '/fn erode_3x3_at(/,/^}/s/min_u8(min_u8(m0, m1), m2)/max_u8(max_u8(m0, m1), m2)/' 'erode_3x3|goal returns|grind' vision vision
    reject wrong_sobel 's/let mag = gx + gy;/let mag = gx;/' 'sobel_mag_3x3|goal returns|grind' vision vision
    reject wrong_hist 's/hist\[v\] = cur + 1;/hist[v] = cur + 2;/' 'sum_list|calc_hist_u8|grind' vision vision
    reject wrong_hamming_bound '/pub fn hamming_distance_256(/,/^}/s/total += pc;/total += pc + 1;/' 'hamming_distance_256|loop-i-preserved|goal returns|grind' vision vision
    reject wrong_qoi_hash 's/) % 64/) % 65/' 'qoi_hash|goal returns|grind' vision vision
    reject inclusive_rect32_iou 's/inter \* (q as u128) > union \* (p as u128)/inter * (q as u128) >= union * (p as u128)/' 'goal returns|ltb|rect32_iou_above_spec|grind' vision vision
    reject wrong_clip_rect 's/let x2 = if r.x2 < img_w { r.x2 } else { img_w };/let x2 = img_w;/' 'goal returns|min|grind' vision vision
    reject wrong_lut 's/dst\[i\] = table\[idx\];/dst[i] = src[i];/' 'lut_spec|ElemSpec|goal|grind' vision vision
    reject wrong_conv3x3 's/dst\[idx\] = conv3x3_at_i32(src, w, h, x, y, k);/dst[idx] = 0;/' 'conv3x3_i32|PixelsI32|goal|grind' vision vision
    reject wrong_crop_roi '/fn copy_roi_u8(/,/^}/s/let srow = (ry + y) \* stride + rx_off;/let srow = y * stride;/' 'roi_byte|Pixels|goal|grind' vision vision
    reject wrong_flip_h 's/let sb = (row + (w - 1 - x)) \* 3;/let sb = (row + x) * 3;/' 'flip_h_idx|PixelsHwc3|goal|grind' vision vision
    reject wrong_rot90_cw 's/let sb = ((h - 1 - dx) \* w + dy) \* 3;/let sb = (dx * w + dy) * 3;/' 'rot90_cw_idx|PixelsHwc3|goal|grind' vision vision
    reject wrong_in_range 's/v >= lo && v <= hi/v > lo \&\& v <= hi/' 'leb|goal returns|grind' vision vision
    reject wrong_count_nz 's/let inc: u64 = if src\[i\] != 0 { 1 } else { 0 };/let inc: u64 = if src[i] == 0 { 1 } else { 0 };/' 'count_nz_prefix|loop-i-preserved|goal|grind' vision vision
    reject wrong_letterbox_unmap 's/let clamped = if mapped < cap { mapped } else { cap };/let clamped = cap;/' 'unmap_coord_spec|goal returns|grind' vision vision
    reject wrong_min_max_loc '/fn min_max_loc_gray(/,/^}/s/if v > mx {/if v < mx {/' 'MinMaxBound|loop-x-preserved|goal|grind' vision vision
    reject wrong_gaussian_hwc3 's/dst\[b11\] = gaussian_3x3_hwc3_at(src, w, h, x, y, 0);/dst[b11] = gaussian_3x3_hwc3_at(src, w, h, x, y, 1);/' 'gaussian_3x3_hwc3|PixelsHwc3Val|loop-x-preserved|goal|grind' vision vision
    reject wrong_absdiff_simd 's/va\.saturating_sub(vb)\.simd_max(vb\.saturating_sub(va))/va.saturating_sub(vb)/' 'absdiff_u8_spec|absdiff_simd_u8|loop-i-preserved|goal|grind' vision vision
    reject wrong_bitwise_simd 's/(va \& vb)\.copy_to_slice/(va | vb).copy_to_slice/' 'theorem:bitwise_and_simd_u8-loop-i-preserved' vision vision
    reject wrong_bitwise_or_simd 's/(va | vb)\.copy_to_slice/(va \& vb).copy_to_slice/' 'theorem:bitwise_or_simd_u8-loop-i-preserved' vision vision
    reject wrong_bitwise_xor_simd 's/(va \^ vb)\.copy_to_slice/(va | vb).copy_to_slice/' 'theorem:bitwise_xor_simd_u8-loop-i-preserved' vision vision
    reject wrong_bitwise_not_simd 's/(!va)\.copy_to_slice/va.copy_to_slice/' 'theorem:bitwise_not_simd_u8-loop-i-preserved' vision vision
    reject wrong_thresh_simd 's/v\.simd_gt(v_thresh)\.select(v_max, v_zero)/v.simd_gt(v_thresh).select(v_zero, v_max)/' 'thresh_bin|threshold_binary_simd_u8|loop-i-preserved|goal|grind' vision vision
    reject wrong_convert_scale_abs '/fn convert_scale_abs_pix(/,/^}/s/if q >= 255 { 255 }/if q >= 255 { 254 }/' 'convert_scale_abs_val|goal returns|grind' vision vision
    reject duplicate_track 's/used\[j\] = true;/used[j] = false;/' 'expected type|grind|omega' tracker tracker
    reject kalman_var_grow 's/if raw > 0 { raw } else { 1 }/var_p + 1/' 'goal returns|overflow' tracker tracker
    reject wrong_erode_simd 's/let m0 = p00.simd_min(p01).simd_min(p02);/let m0 = p00.simd_min(p01).simd_min(p01);/' 'theorem:erode_3x3_simd_gray-loop-x-preserved' vision vision
    reject wrong_dilate_simd 's/let m2 = p20.simd_max(p21).simd_max(p22);/let m2 = p20.simd_max(p20).simd_max(p22);/' 'theorem:dilate_3x3_simd_gray-loop-x-preserved' vision vision
    reject wrong_dilate '/fn dilate_3x3_at(/,/^}/s/max_u8(max_u8(m0, m1), m2)/min_u8(min_u8(m0, m1), m2)/' 'theorem:dilate_3x3_at-returns' vision vision
    reject wrong_nan_replacement '/fn patch_nan_sample(/,/^}/s/if x == x { x } else { replacement }/if x == x { replacement } else { x }/' 'goal returns' vision vision
    reject wrong_float_min '/fn extremum_sample_f64(/,/^}/s/if x < y { x }/if x <= y { x }/' 'goal returns' vision vision
    reject wrong_float_max '/fn extremum_sample_f64(/,/^}/s/if x > y { x }/if x >= y { x }/' 'goal returns' vision vision
    reject wrong_min_lane '/fn min_simd_u8(/,/^}/s/va\.simd_min(vb)/va.simd_max(vb)/' 'theorem:min_simd_u8-loop-i-preserved' vision vision
    reject wrong_max_lane '/fn max_simd_u8(/,/^}/s/va\.simd_max(vb)/va.simd_min(vb)/' 'theorem:max_simd_u8-loop-i-preserved' vision vision
    reject wrong_ieee_sum '/fn arith_sample_f64(/,/^}/s/^        x + y$/        x - y/' 'goal returns' vision vision
    reject wrong_ieee_difference '/fn arith_sample_f64(/,/^}/s/^        x - y$/        y - x/' 'goal returns' vision vision
    reject wrong_ieee_product '/fn arith_sample_f64(/,/^}/s/^        p \* (x \* y)$/        p * (x + y)/' 'goal returns' vision vision
    reject wrong_ieee_absdiff '/fn arith_sample_f64(/,/^}/s/^        (x - y)\.abs()$/        (x + y).abs()/' 'goal returns' vision vision
    reject wrong_ieee_weighted '/fn arith_sample_f64(/,/^}/s/^        ((p \* x) + (t \* y)) + z$/        ((p * x) + (t * y)) - z/' 'goal returns' vision vision
    reject wrong_ieee_scale_add '/fn arith_sample_f64(/,/^}/s/^        (p \* x) + y$/        (p * x) - y/' 'goal returns' vision vision
    reject wrong_ieee_magnitude '/fn arith_sample_f64(/,/^}/s/^        ((x \* x) + (y \* y))\.sqrt()$/        ((x * x) + (x * y)).sqrt()/' 'goal returns' vision vision
    reject wrong_q8_round '/fn blend_q8_pixel(/,/^}/s/+ 128;/+ 127;/' 'goal returns' vision vision
    reject wrong_divide_cutoff '/fn arith_sample_f64(/,/^}/s/if b > 1e-300/if b >= 1e-300/' 'goal returns' vision vision
    reject wrong_sqrt_fallback '/fn arith_sample_f64(/,/^}/s/if a > 0.0/if a < 0.0/' 'goal returns' vision vision
    reject wrong_compare_eq '/fn extremum_sample_f64(/,/^}/s/if x == y { 255.0 }/if x != y { 255.0 }/' 'goal returns' vision vision
    reject wrong_float_dispatch '/pub fn elemwise_f64(/,/^}/s/patch_nans_f64(a, n, p0, out)/patch_nans_f64(b, n, p0, out)/' 'goal returns' vision vision
    reject overlapping_bytetrack_scores 's/rank d < high/rank d ≤ high/' 'error: `omega`: the goal does not follow.*`high` = 0.*`rank d` = 0' tracker tracker proofs/Lib.antt
    reject wrong_mean_std_dev '/pub fn mean_std_dev_u8(/,/^}/s/sum_sq += v \* v;/sum_sq += v;/' 'theorem:mean_std_dev_u8-loop-i-preserved' vision vision
    reject wrong_masked_stats '/pub fn masked_stats_gray(/,/^}/s/sum_sq += v64 \* v64;/sum_sq += v64;/' 'theorem:masked_stats_gray-loop-x-preserved' vision vision
    reject wrong_calc_hist_bin '/pub fn calc_hist_u8(/,/^}/s/let v = src\[i\] as usize;/let v = (255 - src[i]) as usize;/' 'theorem:calc_hist_u8-loop-i-preserved' vision vision
    reject wrong_masked_calc_hist '/pub fn masked_calc_hist_u8(/,/^}/s/let b = bv as usize;/let b = (255 - bv) as usize;/' 'theorem:masked_calc_hist_u8-loop-i-preserved' vision vision
    reject wrong_copy_make_border_hwc3 '/pub fn copy_make_border_hwc3(/,/^}/s/dst\[db + 2\] = v2;/dst[db + 2] = v0;/' 'theorem:copy_make_border_hwc3-loop-x-preserved' vision vision
    reject wrong_copy_make_border_ext '/pub fn copy_make_border_ext_u8(/,/^}/s/dst\[didx\] = const_val;/dst[didx] = 0;/' 'theorem:copy_make_border_ext_u8-loop-x-preserved' vision vision
    reject wrong_integral_image_u64 '/pub fn integral_image_u64(/,/^}/s/integral\[c_idx\] = clamped_above + row_sum;/integral[c_idx] = row_sum;/' 'theorem:integral_image_u64-loop-x-preserved' vision vision
    reject wrong_erode_5x5 '/fn erode_5x5_at(/,/^}/s/min_u8(m2, row_min5_at(src, w, h, y4, x))/max_u8(m2, row_min5_at(src, w, h, y4, x))/' 'goal returns|erode_5x5' vision vision
    reject wrong_dilate_5x5 '/fn dilate_5x5_at(/,/^}/s/max_u8(m2, row_max5_at(src, w, h, y4, x))/min_u8(m2, row_max5_at(src, w, h, y4, x))/' 'goal returns|dilate_5x5' vision vision
    reject wrong_scharr_3x3 '/pub fn scharr_3x3_i32_gray(/,/^}/s/10 \* (p12 - p10)/9 * (p12 - p10)/' 'theorem:scharr_3x3_i32_gray-loop-x-preserved' vision vision
    reject wrong_median_blur_3x3 '/pub fn median9_u8(/,/^}/s/let (_, final_med) = sort2_u8(t0, t1b);/let (final_med, _) = sort2_u8(t0, t1b);/' 'count_le9|median9_u8' vision vision
    reject wrong_find_non_zero '/pub fn find_non_zero_gray(/,/^}/s/out_xy\[p + 1\] = y as u16;/out_xy[p + 1] = x as u16;/' 'theorem:find_non_zero_gray-loop-x-preserved' vision vision
    reject wrong_equalize_hist '/pub fn equalize_hist_gray(/,/^}/s/\* 255 + den \/ 2/* 254 + den \/ 2/' 'theorem:equalize_hist_gray-loop-j-else-total-cdf_min-preserved' vision vision
    reject wrong_rgb_to_hsv '/pub fn rgb_to_hsv_pixel(/,/^}/s/60 + (30 \* (bi - ri)) \/ delta/61 + (30 * (bi - ri)) \/ delta/' 'goal returns|rgb_to_hsv_h' vision vision
    reject wrong_hsv_to_rgb '/pub fn hsv_to_rgb_pixel(/,/^}/s/+ 127) \/ 255/+ 126) \/ 255/' 'goal returns|hsv_to_rgb' vision vision
    reject wrong_nv12_to_rgb '/pub fn nv12_to_rgb_image(/,/^}/s/409 \* v/408 * v/' 'theorem:nv12_to_rgb_image-loop-x-preserved' vision vision
    reject wrong_structuring_elem '/pub fn make_structuring_element_u8(/,/^}/s/if x == cx || y == cy { 1 }/if x == cx \&\& y == cy { 1 }/' 'theorem:make_structuring_element_u8-loop-x-preserved' vision vision
    reject wrong_pyr_down '/pub fn pyr_down_2x_gray(/,/^}/s/6 \* r2/5 * r2/' 'theorem:pyr_down_2x_gray-loop-dx-preserved' vision vision
    reject wrong_otsu_score '/pub fn otsu_threshold_value(/,/^}/s/if score > best_score {/if score >= best_score {/' 'theorem:otsu_threshold_value-loop-t-preserved' vision vision
    reject wrong_match_hamming '/pub fn match_hamming_256(/,/^}/s/best_d <= max_dist/best_d < max_dist/' 'theorem:match_hamming_256-loop-i-preserved' vision vision
    reject wrong_harris_response '/pub fn harris_response_pts_gray(/,/^}/s/25 \* det - tr \* tr/24 * det - tr * tr/' 'theorem:harris_response_pts_gray-loop-k-preserved' vision vision
    reject wrong_gaussian_kernel '/pub fn gaussian_kernel_1d_q15(/,/^}/s/32768i64 - (q_sum as i64)/32767i64 - (q_sum as i64)/' 'theorem:gaussian_kernel_1d_q15-returns' vision vision
    reject wrong_encode_pnm '/pub fn encode_pnm(/,/^}/s/out\[1\] = if channels == 1 { 53 } else { 54 };/out[1] = if channels == 1 { 54 } else { 53 };/' 'theorem:encode_pnm-loop-i-init' vision vision
    reject wrong_encode_bmp '/pub fn encode_bmp_rgb24(/,/^}/s/out\[db\] = src_rgb\[sb + 2\];/out[db] = src_rgb[sb];/' 'theorem:encode_bmp_rgb24-loop-x-preserved' vision vision
    reject wrong_draw_rect '/pub fn draw_rect_hwc3(/,/^}/s/let lx2 = (lx as i64 + ti - 1);/let lx2 = (lx as i64 + ti);/' 'theorem:draw_rect_hwc3-loop-y-preserved' vision vision
    reject wrong_decode_bmp '/pub fn decode_bmp_rgb24(/,/^}/s/dst_rgb\[db\] = buf\[sb + 2\];/dst_rgb[db] = buf[sb];/' 'theorem:decode_bmp_rgb24-loop-x-preserved' vision vision
    reject wrong_decode_pnm '/pub fn decode_pnm(/,/^}/s/dst\[i\] = buf\[s_idx\];/dst[i] = 0;/' 'theorem:decode_pnm-loop-i-preserved' vision vision
    reject wrong_fast_corners '/pub fn fast9_detect_gray(/,/^}/s/if bright >= 9 || dark >= 9 {/if bright >= 10 || dark >= 10 {/' 'theorem:fast9_detect_gray-loop-k-preserved' vision vision
    reject wrong_draw_circle '/pub fn draw_circle_hwc3(/,/^}/s/d += 2 \* (y as i64) + 1;/d += 2 * (y as i64) + 2;/' 'theorem:draw_circle_hwc3-loop-x-preserved' vision vision
    reject wrong_brief_descriptors '/pub fn brief_descriptors_gray(/,/^}/s/if p1 < p2 {/if p1 <= p2 {/' 'theorem:brief_descriptors_gray-loop-b-preserved' vision vision
    reject wrong_median_blur_hist '/pub fn median_blur_hist_gray(/,/^}/s/if acc > half {/if acc >= half {/' 'theorem:median_blur_hist_gray-loop-b-preserved' vision vision
    reject wrong_undistort_point_q16 '/pub fn undistort_point_q16(/,/^}/s/65536 + mul_bounded_i128_spec(k1_128, r2)/65535 + mul_bounded_i128_spec(k1_128, r2)/' 'theorem:undistort_point_q16-loop-it-preserved' vision vision
    reject wrong_optical_flow_bm '/pub fn optical_flow_bm_gray(/,/^}/s/if sad < best_sad {/if sad <= best_sad {/' 'theorem:optical_flow_bm_gray-loop-sdx_u-preserved' vision vision
    reject wrong_sobel_sep_i32 '/pub fn sobel_sep_i32_gray(/,/^}/s/if acc > 2147483647 { 2147483647 } else if acc < -2147483647 { -2147483647 } else { acc as i32 };/0;/' 'theorem:sobel_sep_i32_gray-loop-x2-preserved' vision vision
    reject wrong_exr_pack '/pub fn exr_pack_scanlines_f32(/,/^}/s/let src_c = 2 - c;/let src_c = c;/' 'theorem:exr_pack_scanlines_f32-loop-x-preserved' vision vision
    reject wrong_exr_unpack '/pub fn exr_unpack_scanlines_f32(/,/^}/s/let dst_c = 2 - c;/let dst_c = c;/' 'theorem:exr_unpack_scanlines_f32-loop-x-preserved' vision vision
    reject wrong_packbits_encode '/pub fn packbits_encode_u8(/,/^}/s/let hdr: u8 = (257 - rlen) as u8;/let hdr: u8 = (256 - rlen) as u8;/' 'theorem:packbits_encode_u8-loop-i-preserved' vision vision
    reject wrong_packbits_decode '/pub fn packbits_decode_u8(/,/^}/s/let cnt = 257 - (h as usize);/let cnt = 256 - (h as usize);/' 'theorem:packbits_decode_u8-loop-i-preserved' vision vision
    (( count > 0 )) || exit 1
    echo "Negative shard $shard/$shards: $count of $index controls"
fi
