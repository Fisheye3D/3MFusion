# Architecture

```
src/threemfusion
  model.py       Document, Part, Paint, Color: plain data, no behavior
  io/            reading and writing files
  geometry/      every calculation on shapes; knows nothing about the interface
  app/           the Qt interface; holds no geometry code
  samples/       the original demo models, built by code
  selftest.py    the packaged-build check
```

`app/operations.py` and `app/assembly_ops.py` are the only bridges: they run geometry functions as background jobs (`app/jobs.py`) that report progress and can be cancelled. Results come back as a preview, and `app/session.py` keeps them, with undo, redo and autosave.

## Which library does what

| Operation | Used | Why |
| --- | --- | --- |
| Reading 3MF | own reader on Python's `zipfile` and `expat` | lib3mf does not expose the slicers' paint attributes |
| Decoding and encoding paint | own code (`io/paint_code.py`) | written from the format's behavior; no slicer code is copied |
| Writing 3MF, STL, ZIP | own writer | must carry paint and filament assignments |
| Checking exported 3MF | lib3mf, in tests only | the 3MF Consortium's own strict reader |
| Reading STL | trimesh | |
| Reading OBJ and MTL | own reader | keeps the material on each face |
| Solids, Booleans, plane cuts, splitting into pieces | Manifold | guarantees closed results |
| Simplify | Manifold | stays within a stated tolerance |
| Fitting parts together | own code on NumPy and SciPy (`geometry/register.py`, `assemble.py`) | |
| Ways in, making room, photo comparison | own code (`geometry/insertion.py`, `relief.py`, `picture.py`) on Embree and Manifold | |
| Nearest surface, inside or outside, ray casting | Open3D (Embree) | fast on large meshes |
| Cut surface between colors | own code on NumPy (`geometry/implicit.py`, `partition.py`) | |
| Border smoothing | own code with a SciPy sparse solver | |
| Repair | own code, trimesh for face direction | |
| 3D view | VTK through PyVista and pyvistaqt | |
| Interface | Qt through PySide6 | |

## What makes it fast, and what each part may change

| Part | What it does | Without it |
| --- | --- | --- |
| `geometry/native.py` | The inner loops as compiled code (numba), shared between threads. `set_threads` sets how many | Needed |
| `geometry/gpu.py` | The first surface search on the graphics card (wgpu: Vulkan, DirectX 12 or Metal). Its candidates are measured again by the processor, so the certain places are the same | The processor does it. Measured with 0.6.0: three of four models took longer, one was faster. Any failure of the card leads there too |
| `io/numbers.py` | Reads the long lists of corners and triangles of a 3MF. Anything unusual is left to the XML parser, so the data is the same to the last bit | The XML parser reads all |

`app/options_panel.py` holds the settings, their defaults and what each one does. Threads and graphics card only change the time, never the places. The installed app keeps its compiled code in `%LOCALAPPDATA%\3MFusion\compiled`, made on each computer for its own processor by `3MFusion --prepare`, which the app starts by itself after the first start.

## How a painted model is split

1. **Paint to surface.** Slicers store paint as a subdivision tree on each triangle. The trees are expanded and stitched so that neighboring triangles share every vertex. The surface stays exactly where it was.
2. **Solid.** The original must be a closed solid. If it is not, the app asks for a repair instead of guessing.
3. **Cut surface.** For each color, a field tells whether a point inside the model belongs to that color or to the rest. Within 1 mm of the surface the nearer color decides. Deeper down the field is the solution of a heat-flow equation between the two colors, which gives a smooth cut even under a rough surface. The zero surface of that field is the cut. It meets the outside at the painted border. *Inlay* limits it to a depth, and *straight out* replaces it with walls parallel to a chosen direction.
4. **Split.** The cut surface is turned into a closed cutter, and Manifold divides the solid in two with it. Both halves share the same new faces, so nothing is lost or doubled. The outside keeps the original triangles.
5. **Tidy.** Loose crumbs under 0.3 mm³ join their neighbor.
6. **Check.** `geometry/validate.py` measures the finished parts independently of the code that made them.

### Smart fill

`geometry/areas.py` picks an area by its shape. Details below a chosen size are averaged away, so knitting does not count as an edge. The surface is divided into small calm patches, and neighbors are joined in the order of the average crease along their whole border; a narrow bridge counts as a crease too. The order is kept as a tree, so moving the angle only looks up another level. A picked area is cut off by the same steps as a painted one.

### Where the choice is not obvious

Paint says nothing about the inside of a model, so the inner shape of a part is always a choice. The three methods make that choice visible, and the preview shows it. If a straight cut leaves some paint in a neighboring part because of an undercut, the report states how much.

## How split parts are put together

1. **Saved places.** Bambu Studio keeps the assembled pose of every part apart from its place on the plate. Object and component transforms, part offsets and the shared holes of the slicer's own cut tool are read too. A saved place is only used when the parts really meet there.
2. **Cut faces.** A cut that was not remeshed has the same triangles on both sides, which gives the place exactly (`geometry/exact.py`). Otherwise the outlines of the cut faces are compared (`geometry/seams.py`). Both only take seconds.
3. **Surface search.** Parts that are still open slide over the free surfaces of the others in every turn (`geometry/contact.py`).
4. **Evidence.** Every proposed place of a pair is refined and measured once and remembered (`geometry/evidence.py`): mated area, overlap, gap, and whether the outside runs on over the seam. When parts join, what is known about their pairs adds up.
5. **Order.** The clearest place of the whole model is taken first. A guess comes last and is marked. All joints of a figure then settle together (`geometry/relax.py`), so errors do not add up.
6. **Confidence.** Low when another place fits nearly as well, the contact is small, fades out or can slide, or the parts overlap. The reason for every place taken, and for up to 300 turned down, is in the assembly report.


## Making room

`relief.py` cuts away only material that is hidden when the model is together. The visible outside is protected: a cut that would come near it is refused and marked instead. Every change is measured before and after, is a preview first, and the untouched shape stays in the project file so that it can be restored.
