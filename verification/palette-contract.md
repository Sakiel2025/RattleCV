# Preset identifiers and palette selection

The public integer constants COLORMAP_* select RattleCV's nine-stop RGB
presets. Their independent numeric assignments are in constants_spec.json.
The reviewed RGB triplets in [palette_stops.txt](palette_stops.txt) freeze
the project palettes at the time of review, in hexadecimal by name. They
were transcribed from the production definitions and are regression anchors,
not an independent external color standard. The checker ignores source
comments and the order of lines in this data file. Each name must resolve
to a unique integer and a distinct palette.

For every preset used as the colormap argument to apply_color_map, on any
valid image reaching the preset request, the op 187 header must carry the
same unsigned identifier after its arbitrary u32 pixel count. Decoding that
header and selecting the native branch must yield the designated RGB stops.
JET is both the default Python preset and the native fallback. Custom arrays
use another operation and are outside the integer constant domain.

This contract concerns the identifier from export to table selection. It
does not certify image conversion, arbitrary worker delivery, interpolation
arithmetic or agreement with OpenCV. Those are separate operator obligations.
For regression checks, interpolate each adjacent pair linearly with half-up
rounding over 32 steps. Input 255 selects the last stop exactly.
