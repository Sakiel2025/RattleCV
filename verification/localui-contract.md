# GUI queue reads, window lookup and snapshots

These are operations on the local client state. Use ordinary string names,
integer delays, signed 32-bit key events produced by cvgui, finite ordinary
metadata with immutable scalar values, and integer trackbar triples. Assume
standard Python queue, lock, dictionary, list and float semantics. The
linearization point is the queue operation or the protected lookup/update.
Concurrent cleanup can empty the queue. There is no promise that a particular
keypress will arrive or that a blocked consumer will run by a wall-clock deadline.

The native key producer rejects negative codes before sending event 2. Its
little-endian signed value passes through the event reader unchanged. For
an arbitrary queue prefix, a successful read consumes its first item once
and preserves the tail. An empty result leaves the queue unchanged.

* wait_key_ex converts delay to an integer, then blocks with no timeout for
  nonpositive delay or a timeout of delay / 1000.0 seconds otherwise.
  Return the full code on success and -1 on queue.Empty.
* wait_key calls that operation once and returns -1 for a negative result,
  otherwise its least significant byte.
* poll_key immediately attempts one read, returning -1 for an empty queue
  and the low byte otherwise. Directly injecting a negative value into the
  private queue bypasses the native producer and is outside this contract.
* get_window_property returns -1.0 for a missing window. For a present
  window it returns 1.0 for visible, float(fullscreen) for fullscreen,
  float(flags) for autosize, width divided by positive height for aspect
  ratio, and 0.0 for nonpositive height or unrecognized IDs. This includes
  the currently unsupported TOPMOST ID. It makes no local changes.
* save_window_parameters returns None. A missing window leaves all snapshots
  untouched. Otherwise replace only the named snapshot with a shallow copy
  of the metadata and a fresh dictionary of separately copied trackbar lists.
  An absent trackbar map acts as an empty map. A copy error before the final
  assignment leaves the prior mapping unchanged. The lock is released on exit.

Signature, coercion and other unexpected errors propagate. None of these
operations starts a process or takes ownership of an image buffer.
