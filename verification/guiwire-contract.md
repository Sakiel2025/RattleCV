# Wire-protocol and state-machine contracts for all 23 remaining GUI interfaces

These 23 functions complete 100% (`32/32`) of the frozen `C_gui` public
interface set in `python/rattlecv/_gui.py`, paired with the native `cvgui`
command handler in `gui_cli/src/main.rt` and `extra_cli` `op 101` (`term_show`).

## Window lifecycle and loopback server
- `start_window_thread()` calls `_GUI.ensure_started()` and returns `0`.
- `serve(port=8765, host="127.0.0.1", open_browser=False)` starts `_GUI` on
  loopback `127.0.0.1` and returns the URL.
- `named_window(winname, flags=WINDOW_AUTOSIZE)` initializes `win_meta[wname]`
  under `_GUI.lock`, updates `flags`, and sends `cvgui` command `8` (`<BH` +
  UTF-8 name + `<i` flags).
- `destroy_window(winname)` removes `wname` from `trackbar_vals`, `trackbar_cbs`,
  `win_meta`, and `mouse_cbs` under `_GUI.lock` and sends `cvgui` command `5`
  if the server process is running.
- `destroy_all_windows()` calls `_GUI.shutdown()`.

## Window geometry, metadata, options and frame transmission
- `imshow(...)` normalizes non-`uint8` images, validates `(H, W)` or `(H, W, 3)`
  within `[1, 8192]`, rejects UTF-8 names/meta > 65535 bytes, optionally sends
  `history` (cmd `18`), `history_group` (cmd `20`, checked `u32`), `inspect`
  (cmd `19`), updates `win_meta[wname]["w"/"h"]`, and sends `cvgui` command `2`
  (`<BH` name + `<H` meta + `<HHB` `w, h, ch` + raw contiguous bytes).
- `enable_history(winname, max_frames=120)` clamps `cap` to `[0, 600]` and
  dispatches `_set_window_option(..., "history", cap, 18, "<I")`.
- `set_inspect(winname, enabled=True)` dispatches
  `_set_window_option(..., "inspect", int(bool(enabled)), 19, "<B")`.
- `resize_window` (cmd `9`, clamping `disp_w/disp_h >= 0`), `move_window`
  (cmd `10`), `set_window_title` (cmd `11`), and `set_window_property` (cmd `12`,
  updating `fullscreen`/`flags` for `WND_PROP_FULLSCREEN`/`WND_PROP_AUTOSIZE`).
- `load_window_parameters(winname)` reads `_GUI.saved_params.get(wname)` and
  restores geometry, title, and trackbar `(min, max, pos)` in order.

## Trackbars, buttons, overlays, ROI and terminal rendering
- `create_trackbar` (cmd `3`): clamps `max_val = max(0, count)` and
  `val in [0, max_val]`, stores `[val, 0, max_val]` and callback under lock.
- `set_trackbar_pos` (cmd `4`), `set_trackbar_min` (cmd `13`), `set_trackbar_max`
  (cmd `14`): raise `KeyError` if absent; clamp `cur[0]` inside `[min, max]`.
- `create_button` (cmd `15`): maps `QT_CHECKBOX -> 1` else `0`, stores callback,
  returns `1`.
- `display_overlay` (cmd `16`) & `display_status_bar` (cmd `17`): send UTF-8
  text and schedule daemon clear timer when `delayms > 0`.
- `select_roi` (cmd `6`, cancel `7` on timeout) & `select_rois` (loops until
  zero-area rect or Esc/Enter `27`/`13`).
- `term_show` validates `uint8` HW/HWC3, clamps `(tw, th)` to `[1, 512]` with
  even `th >= 2`, resizes, and dispatches `extra_cli` `op 101`
  (`render_term_halfblock_ansi`).
