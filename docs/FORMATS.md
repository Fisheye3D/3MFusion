# File formats and compatibility

"Tested" means that a file was really opened or saved, not that it should work.

| File | Read | Write | How it was tested |
| --- | --- | --- | --- |
| 3MF from OrcaSlicer, painted | yes | yes | OrcaSlicer opened a painted 3MFusion file and saved it again. The paint, colors, names and positions read back the same. |
| 3MF from Bambu Studio 2.0 | yes | see below | One real, unpainted project: names, colors and positions were read. |
| 3MF from Bambu Studio, painted | yes | expected | Three real MakerWorld projects: colors, parts and positions were read, and they were split. Negative parts such as keyholes are cut out on import; other helper volumes are reported and left out. Opening an export in Bambu Studio is not tested. |
| 3MF from PrusaSlicer, painted | expected | no | Only tested with a file built by hand. |
| 3MF with standard materials and color groups | yes | as materials | Built by hand. |
| 3MF with textures | shape only | no | The app says that the texture colors were not read. |
| STL, binary and text | yes | binary | STL has no colors or units; millimeters are assumed. |
| OBJ with MTL colors | yes | no | Texture images are not used. |

Exports without paint pass the strict mode of the 3MF Consortium's lib3mf. Exports that keep paint do not, because the slicers' paint attribute is not part of the 3MF standard. lib3mf opens them with a warning, as it does for files from the slicers themselves.

Bambu Studio has not been run with a 3MFusion file yet.

## What an export leaves out

Print settings, filament profiles, plates and thumbnails from a slicer project are not carried over. The app says so when you export. The source file is never changed.

## Safety limits when opening files

Files are treated as untrusted. The reader limits the number of files in a package, their unpacked size and their compression ratio, refuses encrypted packages, never unpacks to disk, and refuses XML that declares entities.
