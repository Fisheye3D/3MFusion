# Test report

Version 0.5.0, 28 December 2026. Windows 11, Intel Core i9-10900K, 32 GB of memory, Python 3.13.14.

## Summary

- **Assembly on models with a known answer:** on 68 new test models, 0.5.0 put 440 of 470 parts in the right place and called no wrong place certain. Version 0.4.0 managed 241, with 23 wrong places called certain. The median time fell from 6.3 to 4.5 seconds, the slowest twentieth from 317 to 42 seconds. They are made by `benchmarks/models.py` and measured with `benchmarks/run.py`.
- **Automated tests:** 180 of 180 passed on Windows 11 on the final code. GitHub runs the 159 tests that need no display on Windows, Linux (Intel/AMD and ARM) and macOS (Apple silicon and Intel), and the 21 window tests on both kinds of Linux. A release is only published when all of them pass.
- **Found by the first runs on other processors:** on ARM, distances to color borders were wrong, which touched border smoothing, the brush and the split check, but not the split itself. They are now computed exactly on every processor. The estimate of the thinnest wall when making room depended on chance, and is now steady.
- **An open question from earlier:** While 0.2.0 was made the window test failed once, while several heavy jobs ran at the same time: the assembly check gave no result. That step then passed 1,212 repeats and the next full run. The cause was not found.
- **Packaged Windows app:** built with PyInstaller. It passed its self-test (split, export, reading back, reassembly) and a window test in which it presses its own buttons, from import to export, for one split and one painted model. File dialogs were not part of that. The installer was built with Inno Setup, installed without questions into a test folder, passed the self-test there, and removed itself completely.
- **Real models:** 17 files. Eight painted ones were split and nine split ones put together. Every export was read back and compared. They are other people's work, so they are neither included nor listed here.
- **Bambu Studio 2:** its command line read three exports without an error and saved them again. All parts kept their triangles, volumes and distances to each other. The window of Bambu Studio was not used.
- **OrcaSlicer:** tested with version 0.1.0 only. The file format has not changed since.
- **Installers for macOS and Linux:** built by GitHub, where each packaged app passed its self-test (split, export, reading back, reassembly). Nobody has used them on a real Mac or Linux computer yet, and their windows have not been looked at.
- **Not tested:** a second Windows computer, and a real print. See [known limitations](KNOWN-LIMITATIONS.md).

## Precision and speed of splitting

Measured with version 0.1.0 and `scripts/benchmark.py`: through-body split at the standard step of 0.35 mm. The checks are separate code from the splitter.

| Model | Triangles | Parts | Import | Split | Check | Missing or doubled volume | Outside moved | Border moved (99% / most) | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clockwork Hummingbird | 18,058 | 5 | 0.1 s | 13.8 s | 2.1 s | 9.4e-12 mm³ | 0.0057 mm | 0.21 / 0.24 mm | pass |
| Enchanted Mushroom Lantern | 33,550 | 5 | 0.3 s | 20.1 s | 2.0 s | 2.5e-10 mm³ | 0.0000 mm | 0.10 / 0.15 mm | pass |
| Large painted sphere | 327,680 | 3 | 0.0 s | 13.4 s | 2.7 s | 0.0e+00 mm³ | 0.0000 mm | 0.04 / 0.04 mm | pass |
| Knitted teddy bear, a real MakerWorld project | 838,212 | 2 | 6.7 s | about 19 s with its check |  | under the limit | 0.0000 mm | 3.05 / 4.84 mm | pass |
| Figure in a hoodie, a real MakerWorld project | 33,826 | 4 | 0.3 s | about 60 s | about 3 s | under the limit | 0.0000 mm | 0.52 mm at most | pass |
| Wall art, a real MakerWorld project | 998,050 | 4 | 32 s | 67 s | 19 s | under the limit | 0.0000 mm | 0.28 mm at most | pass |

What the columns mean: *missing or doubled volume* is the largest of the volume in no part, the volume outside the original, and the volume in two parts. *Outside moved* compares the finished parts with the original surface. *Border moved* is how far wrongly colored surface reaches from the painted border.

## Pass limits

A split is only reported as passed when every part is a closed solid, the parts rebuild the original volume, no parts overlap, and the outside moved by no more than 0.01 mm. A color that ends up without a part, or paint that lands in another part further than one step from its border, is reported in words.

## What the tests cover

| Area | Examples |
| --- | --- |
| Paint data | known filament codes, random nested paint, damaged codes |
| Reading | painted 3MF, a file saved by OrcaSlicer, Bambu Studio layout with separate object files, PrusaSlicer paint, standard materials, STL, OBJ, damaged files, a zip bomb |
| Splitting | cube with exactly known volumes, sphere, inlay depth, straight walls, one color or region only, every region apart, clearance, tiny regions, open meshes refused, cancel, 327,680 triangles |
| The checker itself | damaged parts, missing volume and overlaps are noticed |
| Borders | smoothing, push and pull, brush, small islands kept |
| Time left | the number follows the progress and respects the time limit |
| Repair | holes, stray faces, flipped and doubled faces, rebuild, simplify within tolerance |
| Connectors and cuts | pins fit their sockets and stay inside, thin parts refused, coupon, plane cut volumes |
| Export | lib3mf strict reading, parts reopen closed and in place, nothing is overwritten, project files |
| Saved positions | plate layout and assembled pose, components, nested objects, units, a wrong saved position, missing ones, parts laid out beside the others, parts that really float |
| Matching | torn, curved and pegged faces in any orientation, five blocks in a row without drift, equal parts, a part that belongs elsewhere, a second copy of a large part, two complete figures, a snug place without an outline, square pegs and tapered plugs, a part that swallows a small one, flat cuts reported as uncertain, connectors, cancel |
| Ways in | straight, from behind, order of assembly, trapped parts with the names of the parts that hold them |
| Making room | exact clearance, hidden relief, outside unchanged, smallest wall, undo and restore |
| Pictures | finds the side a photo shows, tells a wrong arrangement from the right one, picks the right one of two equal holes, is offered when parts are left open, uses the pictures inside a 3MF by itself and skips damaged ones, never picks a place that hides the part |
| Rough models | 20,000 crumbs, hollows, pinholes, turned faces, painted spots that are too fine |
| The real window | the loading page with moving progress, cancelling while a file is read, the color workflow and the assembly workflow from import to export, driven through the app's own buttons and mouse events |

## Known gaps

- Downloaded and supplied models are not in the repository because of their licences. The automated tests use models built by code with the same kinds of flaws, and the real files are run with `scripts/test_model.py`.
- The window tests run on Windows and Linux, not on macOS, because GitHub's Macs have no usable display for them.
- Print fit is not proven. The clearance is measured in the model, not on plastic. Print the fit coupon first.
