# Known limitations

Version 0.6.1. Nothing here is hidden by the app: it reports each of these cases when it meets one.

## Putting models together

- **Flat cuts are found by their outline.** Two plain flat faces touch well in any turn, so the place is only certain where the outside of the model runs on over the seam. A rounded, smoothed or damaged edge can hide that. Where at least the shapes of the two faces match, the place is shown as a best guess. Otherwise the part stays apart. The app marks it, frames it in the view, and offers *Next place*.
- **Equal parts can change places.** Two identical eyes are interchangeable, and the app treats them so.
- **A part whose cut face was reshaped by hand** may not be found, because the search needs surfaces that really lie on each other within about 0.35 mm.
- **A model with many small parts and a gap at every cut is a little off at the far end.** With 40 parts and 0.15 mm of clearance, single parts ended 0.6 to 0.7 mm from their exact place, although each joint is closed.
- **Groups that hardly touch stay apart.** When only a few square millimetres join two halves of a figure, the app says so instead of guessing.
- **Files with twenty or more loose parts take minutes.** On a fast desktop computer (Core i9-10900K, GeForce RTX 3090) the test models with up to 48 parts took from 10 seconds to six and a half minutes, loading included. One with 55 parts took 12 minutes, and one with 75 parts took 17 minutes. A slower one needs longer. Without a graphics card, three of the four models tried took 9 to 31 percent longer, and one took 10 percent less. The search can be cancelled. It stops after two hours, keeps what it found, and marks the parts it did not try. Positions saved in the file need no search and take seconds.
- **Some models still come out in several groups.** Four of the real test models do.
- **Round or loose joints do not show one place.** A round pin fits in any turn, and rings with a millimetre of play fit anywhere. Such parts stay a guess or without a place. In one test model with five such pieces, four stay without one.
- **The sorting of objects follows rules and can be wrong.** It looks at material, shape, name and what the slicer stored. When it would leave something out, it shows you the list with its reasons first, and you decide.
- **Thin glued-on details**, such as a flat badge on a large smooth surface, can slide or turn without a measurable difference. They come out as uncertain.
- **A confident match can still be wrong.** None is known in the models tested with 0.6.1, but only six real files hold their own finished assembly to compare with. The others were judged by eye. Confidence is measured from the shapes, not known. Look at the preview before you keep it, above all where a part has only a small mating face. A part that lies snugly somewhere without its outline matching anything there is now only called a best guess. In the tests this caught a tongue that lies in a sleeve. It also asks for a look at a few parts that are right.
- **Spare and alternative parts** of a file, such as a second base ring, have no place in the finished model and come out as *no place found* or as a separate assembly. When a large part is there twice, such as a robe, the figure is built on one of them and the other is set aside. This needs two parts of the same shape and color. A thing that is there once whole and once in pieces, like a chair, is recognized by its shape and marked *Not used*.
- **Parts that screw together are not found.** Rings with a thread or a bayonet lock touch each other only loosely, and fit in many turns. They stay beside the figure for you to place.
- **Small parts that hold on to almost nothing are only a guess.** An eye or a logo that touches the figure with a small part of itself can fit in many spots. Since 0.6.0 such a place is shown as *Check!* instead of certain, and the part gives way when another one fits the spot clearly better. Some of these guesses are right, so look before you move them.
- **Possible extras are recognized by rules.** Loose dowels, second copies and other versions of a part are marked *Extra?* when they are left without a place. The app cannot know what the designer meant. Nothing is hidden or removed.
- **The graphics card was tried on one model only**, a GeForce RTX 3090. Any other card that Vulkan or DirectX 12 offers should work, and when it does not, the app goes on with the processor.
- **Ways in are straight moves**, tried in about 230 directions. A part that must be tilted or twisted into place is reported as blocked, although a hand might manage it.
- **The time left is an estimate and can be far off.** It is corrected all the time. For an assembly it was typically wrong by a factor of two, sometimes four, because nobody can know how many tries the search will need. Loading and splitting are closer.
- **Reference pictures are supporting evidence only.** The comparison uses the outline and the colors of a photo, and works best when the model is framed with *Mark the model*. A picture can only choose between places that already fit by shape. It cannot find a new place or join separate assemblies, and it needs most of the figure to be together already. Pictures rarely decide anything, and they do not make an assembly faster. In a test, 30 parts of two models were turned or moved out of their right places, and the pictures inside the files had to choose: 1 part came back to the right place, 28 stayed undecided, and 1 small round pupil was left in its turned position, which hardly shows. With the real open questions of two models the pictures were recognized but could not decide.

## Making room

- Hidden trimming refuses to touch anything within reach of the visible outside. Where the only way in would need that, the app says so and leaves the part alone.
- The smallest wall is measured at sample points, not everywhere.

## Splitting

- The model must be a closed solid. Turned faces and pinholes are repaired automatically and noted. A missing side is refused with its place, and *Repair* or *Rebuild* are offered.
- **Slivers of paint a few thousandths of a millimetre wide can take the color beside them.** Everything larger is kept. On the most finely painted test model, 97 % of the area in spots under 0.5 mm² kept its color, and all larger ones did. An area that could not be split is listed with its place.
- **Where the original mesh folds into itself, paint can lie inside the solid.** It then belongs to no outside and appears in no part. On one test model this is 0.4 % of the painted surface.
- **Through-body parts are often shaped so that they cannot be slid together**, because the cut follows the paint. Use *straight out* where parts must be assembled after printing, or make room in the Assemble workspace.
- A few edges where sheets of the surface touch can remain, or come from the original file (0 to 38 per part in the tested models). Every exported part had zero open edges.
- Very large models use a coarser step to stay within memory.
- Texture colors are not read. Support painting is not carried over.
- Smart fill judges the shape of the surface. Where an area runs into its surroundings without a crease, it cannot tell where to stop, and the angle, the bump size or a second click with Ctrl has to help.
- Single border points cannot be dragged. Borders are edited with smoothing, push and pull, and a brush.

## Not tested

- A real print. Clearances are measured in the model, not on plastic. Print the fit coupon first.
- Opening the exports in the window of Bambu Studio. Its command line reads them, keeps every part in place, and saves them again. OrcaSlicer 2 opened the exports of five split models.
- macOS and Linux on a real computer. GitHub builds the installers and runs the automatic tests and a self-test there, but nobody has reported using them yet.
- A second Windows computer.
