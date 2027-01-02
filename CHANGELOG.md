# Changes

## 0.6.1

- Two equal loose plugs could both end up in the same joint. Then that joint did not close, the next one had no plug, and parts stayed apart or were only guessed. Now a plug tries the next hole before anything is guessed. Which hole a plug took first depended on tiny differences between computers, so this could happen on any system.
- Before the search, the app sorts the objects of a file: part, connector, another version, complete figure, optional part, printed note, leftover. When something would be left out, a list opens that gives the reason for each object, and you choose with tick boxes. **Choose objects...** opens it at any time.
- A large body with small parts around it is no longer taken for the complete figure. 0.6.0 left out the body of one real model that way.
- The complete figure beside its parts is also recognized when nothing in the file is called after it: it has as much material as all the parts together.
- When a loose plug sits in both halves of a joint, the joint cannot close. Where one pair of halves clearly fits best, the app now takes one of the plugs out and closes it. If nothing but the plug shows the place, it stays a guess.
- A few parts that hold each other but hang in the air beside the figure could be counted as certain. Now they are a guess.
- Two loose pins are no longer joined to each other end to end. Pins that find no hole are no longer called second copies.
- A part whose stored place cuts only a little into its neighbor is kept there as a guess, when the other parts are all where the file has them. Before, it was left without a place.
- The same object once painted and once plain in one file counts as two versions, not as two parts.
- Some files show the figure in the slicer's assembly view only roughly, with the parts a little apart. When the parts already placed agree with such a view, the app now looks for the others close to where it has them. That found both hind feet of a real figure that stayed apart before, and it tells two equal holes apart.
- After a split, every tiny painted spot is checked one by one. Spots that took the color around them are listed with their place, and spots buried in folds of the model are counted.
- The check says how many crossing triangles were in the model already, and how many are new.
- The experimental Color Split AI Assist is gone. On 21 real painted models nearly everything it found was narrower than a 0.4 mm nozzle, which **Smallest detail** handles already, and on one figure it took painted shadow lines for specks.
- On systems with a wider font, the Options column no longer cuts off its texts.
- The tests allow slow computers more time.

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
