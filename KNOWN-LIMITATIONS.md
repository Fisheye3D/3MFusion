# Known limitations

Version 0.5.0. Nothing here is hidden by the app: it reports each of these cases when it meets one.

## Putting models together

- **Flat cuts are found by their outline.** Two plain flat faces touch well in any turn, so the place is only certain where the outside of the model runs on over the seam. A rounded, smoothed or damaged edge can hide that. Where at least the shapes of the two faces match, the place is shown as a best guess. Otherwise the part stays apart. The app marks it, frames it in the view, and offers *Next place*.
- **Equal parts can change places.** Two identical eyes are interchangeable, and the app treats them so.
- **A part whose cut face was reshaped by hand** may not be found, because the search needs surfaces that really lie on each other within about 0.35 mm.
- **A model with many small parts and a gap at every cut is a little off at the far end.** With 40 parts and 0.15 mm of clearance, single parts ended 0.6 to 0.7 mm from their exact place, although each joint is closed.
- **Groups that hardly touch stay apart.** When only a few square millimetres join two halves of a figure, the app says so instead of guessing.
- **Files with twenty or more loose parts can take several minutes.** The nine test models took from 9 seconds to about 8 minutes on a fast desktop computer. A slower one needs longer. The search can be cancelled. It stops after two hours, keeps what it found, and marks the parts it did not try. Positions saved in the file need no search and take seconds.
- **Some models still come out in several groups.** One of the nine test models does. Its file holds the finished figure as one piece, a chair in one piece and the same chair in halves, and loose parts for both.
- **Thin glued-on details**, such as a flat badge on a large smooth surface, can slide or turn without a measurable difference. They come out as uncertain.
- **A confident match can still be wrong.** At least one is known in the nine real models: a tiny piece of lettering, called 91 % certain on a bird's foot. Confidence is measured from the shapes, not known. Look at the preview before you keep it, above all where a part has only a small mating face. A part that lies snugly somewhere without its outline matching anything there is now only called a best guess. In the tests this caught the tongue of a figure, which still lies in a sleeve. It also asks for a look at a few parts that are right.
- **Spare and alternative parts** of a file, such as a second base ring, have no place in the finished model and come out as *no place found* or as a separate assembly. When a large part is there twice, such as a robe, the figure is built on one of them and the other is set aside. This needs two parts of the same shape and color. Two versions of the same thing, one whole and one cut into pieces, are not recognized: select the parts that belong together before pressing *Assemble automatically*.
- **Ways in are straight moves**, tried in about 230 directions. A part that must be tilted or twisted into place is reported as blocked, although a hand might manage it.
- **The time left is an estimate and can be far off.** It is corrected all the time. For an assembly it was typically wrong by a factor of two, sometimes four, because nobody can know how many tries the search will need. Loading and splitting are closer.
- **Reference pictures are supporting evidence only.** The comparison uses the outline and the colors of a photo, and works best when the model is framed with *Mark the model*. A picture can only choose between places that already fit by shape. It cannot find a new place or join separate assemblies, and it needs most of the figure to be together already. Pictures rarely decide anything, and they do not make an assembly faster. In a test, 30 parts of two figures were turned or moved out of their right places, and the pictures inside the files had to choose: 1 part came back to the right place, 28 stayed undecided, and 1 small round pupil was left in its turned position, which hardly shows. With three questions that were really open, the pictures were recognized but could not decide.

## Making room

- Hidden trimming refuses to touch anything within reach of the visible outside. Where the only way in would need that, the app says so and leaves the part alone.
- The smallest wall is measured at sample points, not everywhere.

## Splitting

- The model must be a closed solid. Turned faces and pinholes are repaired automatically and noted. A missing side is refused with its place, and *Repair* or *Rebuild* are offered.
- **Painted detail finer than about two cutting steps gets the color around it** (0.7 mm at standard quality, 0.4 mm at fine). The app lists these spots with their place. The shape itself is always complete.
- **Through-body parts are often shaped so that they cannot be slid together**, because the cut follows the paint. Use *straight out* where parts must be assembled after printing, or make room in the Assemble workspace.
- A few edges where sheets of the surface touch can remain, or come from the original file (0 to 38 per part in the tested models). Every exported part had zero open edges.
- Very large models use a coarser step to stay within memory.
- Texture colors are not read. Support painting is not carried over.
- Smart fill judges the shape of the surface. Where an area runs into its surroundings without a crease, it cannot tell where to stop, and the angle, the bump size or a second click with Ctrl has to help.
- Single border points cannot be dragged. Borders are edited with smoothing, push and pull, and a brush.

## Not tested

- A real print. Clearances are measured in the model, not on plastic. Print the fit coupon first.
- Opening the exports in the window of Bambu Studio. Its command line reads them, keeps every part in place, and saves them again. OrcaSlicer was tested with version 0.1.0, and the file format has not changed since.
- macOS and Linux on a real computer. GitHub builds the installers and runs the automatic tests and a self-test there, but nobody has used them yet.
- A second Windows computer.
