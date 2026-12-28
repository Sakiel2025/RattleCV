# Small record classes and exception type

Assume standard, unmodified Python built-ins, ordinary class construction,
sufficient resources and conversions that do not modify the instance or module
by reflection. No project-defined resource management or destructor is present.
Ordinary Python signature binding errors occur before the constructor body.

* KeyPoint takes x and y followed by size, angle, response, octave and class_id
  with defaults 16.0, -1.0, 0.0, 0 and -1. The first assignment stores the
  ordered pair of floating-point coordinates in pt. The next three fields use
  float and the last two use int, in argument order.
* DMatch takes query_idx, train_idx, distance and optional img_idx (default 0).
  Store their int, int, float and int conversions in queryIdx, trainIdx,
  distance and imgIdx respectively.
* Frame is a named tuple with rows, minimum, p and q in that order. The last
  three default to 0, 1 and 2. It preserves references, including the mutable
  rows sequence. It performs no validation or copies. Tuple slots cannot be
  rebound. NamedTuple construction and inherited methods follow Python typing
  and tuple semantics. Row validation belongs to encode.
* NonFreeAlgorithmError inherits RuntimeError without overrides. Construction,
  args, string representation, exception chaining and lifetime follow the
  standard exception protocol. No backend interaction is performed.

For the two mutable records, the postcondition holds immediately after ordinary
construction. Attributes can subsequently be reassigned. If a conversion
raises, the same exception propagates and construction returns no instance.
On explicit reinitialization, earlier completed fields have changed, while the
failing field and subsequent fields retain their previous values. Both
coordinate conversions must succeed before pt is written. No rollback or
runtime type enforcement is implied. Caller-defined subclasses are excluded.
