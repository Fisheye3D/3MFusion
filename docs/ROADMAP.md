# Roadmap

Known limitations are in [KNOWN-LIMITATIONS.md](../KNOWN-LIMITATIONS.md).

## Next, in order

1. **Splits that can always be pushed together.** Choose the cut so that no part is trapped, instead of making room afterwards.
1. **A real print** of a split and a reassembled model, and exports opened in Bambu Studio.
1. **Try the macOS and Linux builds** on real machines.
1. **Joints:** dovetail, wave, zigzag and key shapes along a cut, next to the present pins.
1. **A right place for thin eyes, pupils and logos** that touch the figure only a little. They are the parts most often left as a guess.
1. **Border points** that can be added, moved and deleted. Smart fill for painting.
1. **Sketch and curve cuts.**
1. **Printer preparation:** printer profiles, plates, arranging, splitting oversized parts, part numbers.
1. **More samples:** the Mechanical Chameleon and the Geometric Mountain Diorama.
1. **Texture colors** turned into paint.

## Where to continue in the code

- A new cut shape is a new field next to `_cutter` and `_directed_cutter` in `geometry/partition.py`. The validation and the preview work with it unchanged.
- A new joint belongs beside `add_pins` in `geometry/connectors.py`.
- Fitting parts lives in `geometry/register.py` (one pair) and `geometry/assemble.py` (all parts). `scripts/test_model.py` runs a real file through import, assembly or split, export and reading back.
- A new workspace is a panel in `app/main_window.py` plus an entry in its workspace list.
- A new option is one line in `DEFAULTS` and one control in `app/options_panel.py`. What it changes belongs in `change` or `apply_view`, and its explanation in `scripts/make_guide.py`, which stops when one is missing.
