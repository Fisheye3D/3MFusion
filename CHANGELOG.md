# Changes

## 0.6.0

### Splitting by color

- The split now follows the painted borders exactly near the surface, instead of within a fraction of the cutting step. Strokes thinner than the step are kept.
- **Smallest detail**: 0 keeps every painted area. A larger value gives areas narrower than that the color around them, and the messages list what was changed.
- Walls inside split parts no longer pass through each other.
- The check after a split is no longer confused by sheets that lie buried inside the original mesh.
- The check after a split also reports painted surface that ends up in no part, and it now looks for triangles that pass through each other in large models too.
- STL files of split parts keep parts apart that only touch along an edge.
- **Color Split AI Assist**, experimental and off at first. A small model that comes with the program looks for stray specks in paint that was made from a picture. It only proposes, and it runs on your computer.

### Putting parts together

- **The app reads what the file says about its parts.** Cuts made in the slicer are put back exactly, with their pins. Stored positions are used when the surfaces confirm them. A whole figure beside the loose parts, and the second version of a chair or a base, are marked **Version** instead of being counted as left-over parts.
- Plugs that sit loosely in their hole, and plugs that stop before the bottom of it, are recognized.
- Rows of equal plugs: each one finds a hole of its own. Loose pins wait until the real parts are together.
- Parts that are only laid out side by side for printing are no longer called **Saved**. A part that nothing confirms is a guess.
- Small parts that are much alike, such as the left and the right highlight of two eyes, are called a guess when both fit each other's place as well.
- When something small is put to a figure as a guess, the figure keeps its certain parts.
- When the search found a few good places early, it stopped before it had looked everywhere. Now it looks everywhere, in about the same time.
- **Next place** could point to a wrong spot after two groups had been joined. Fixed.
- Much faster. The time-consuming calculations are compiled, run on several processor cores, and use the graphics card when there is one. Without a graphics card everything works the same, only slower.
- More accurate. Sections on square plugs no longer end a quarter turn off, a hole keeps the part that fills it best, and parts in the way look for another place.
- More careful. Small parts that hold on to almost nothing are a best guess instead of certain, and give way to a part that fits their spot better.
- Parts that may not belong in the figure, such as spare dowels, copies and other versions of a part, are marked **Extra?** with the reason.
- When parts are left without a place, a message explains how to place them with two clicks, with a link to [directions with pictures](docs/PLACE-PARTS-BY-HAND.md).

### The app

- New **Options** tab: mouse buttons, turning and zoom, dark or light, processor threads, graphics card, messages and the recovery copy.
- 3MF files open much faster, above all painted ones and large ones.
- After the first start of a new version the app prepares its calculations for your processor in the background. This takes about a minute and happens once.

### For developers

- New libraries: wgpu and rendercanvas (BSD-2-Clause) with cffi and pycparser. Listed in THIRD-PARTY-NOTICES.txt.
- `geometry/native.py` (compiled code), `geometry/gpu.py` (surface search on the graphics card), `io/numbers.py` (reading lists), `app/options_panel.py`.

## 0.5.0

First public beta.
