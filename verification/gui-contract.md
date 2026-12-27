# Local GUI state contracts

Scope is the public Python operation on the local mirror. The model assumes successful
package import, built-in string names, a working Python lock, ordinary dictionaries,
integral window geometry, and valid trackbar triples [position, lower, upper].
Callbacks and parameters are opaque references without reentrant finalizers.
The lock protects each operation. A read observes the state inside the critical section.
An update takes effect at the dictionary write or removal. The context manager releases
the lock on return and on an absent-trackbar exception. These operations send no frames,
start no processes and transfer no ownership of pixel buffers.

- current_ui_framework always returns RATTLECV_NATIVE_WEBGUI without accessing state.
- set_mouse_callback returns None. None removes the named binding even when absent.
  Otherwise the map retains the callback and parameter in that order. Every other key
  is unchanged. A callback already read by the event thread may still run. Registration
  does not provide a delivery guarantee or cancel an in-flight callback.
- get_window_image_rect returns four zeros for a missing window. For a present window it
  returns x, y and each display dimension independently falling back to its image dimension
  on zero. It leaves state unchanged.
- get_trackbar_pos returns the first slot of the requested triple. Absent windows and
  absent trackbars raise KeyError. It leaves state unchanged.

The translator accepts only these local effect forms. It normalizes the two possible lookup
outcomes, splits display fields on zero, and observes a dictionary update at an arbitrary key
equal to or different from the target. Free values stay distinct to detect transposition.
The proof trusts Python AST, built-in types, synchronous lock semantics and the translator.
The contracts do not cover the event reader, shutdown, browser delivery or GUI server.
