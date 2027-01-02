# Place a part by hand

Sometimes **Assemble automatically** cannot place every part, and 3MFusion tells you so. This page shows how to place
the remaining parts yourself. It usually takes two clicks for each part. You show the spot, and the app does the exact fit.

## Why some parts are left over

3MFusion compares the surfaces of the parts and looks for the place where two of them fit together. That does not always work:

- The part touches the model only a little, such as a thin eye or a small logo.
- The part fits in many places equally well, such as a flat piece on a large smooth surface.
- The designer left a wide gap between the parts, or changed one of the surfaces.
- The part does not belong in your figure. Many downloads hold spare parts, loose connectors or a second version of a part.
  The app marks those as **Extra?** or **Not used** when it can tell. Was a part you need left out? Press **Choose objects...**,
  tick it, and press **Put the ticked ones together**.

A part without a place is reported openly. Nothing is hidden, deleted or changed. The model is complete only when you have placed
the parts that belong in it.

## Two clicks for each part

Press **Keep result** first if the preview of the automatic assembly is still open. Parts without a place show **No place** in the
**Fit** column of the parts list, and parts where the app had to guess show **Check!**

1. Choose **Assemble** at the top and press **Click where it goes...** in the panel on the right.

   ![The stem lies beside the base of the mushroom](guide/aim-1.png)

2. Click the part, **on the side that will touch the model**. The part turns see-through.

   ![The stem was clicked at its lower end](guide/aim-2.png)

3. Click the spot on the model where the part belongs. The app fits the part there and shows a preview.

   ![The stem stands in its place on the base](guide/aim-3.png)

4. Turn the model and look at it from several sides. Press **Keep result** if it is right, or **Discard** and try another spot.

You can undo every step with Ctrl+Z.

## When it does not work at once

| What you see | What helps |
|---|---|
| The part sits on the wrong side, or looks the wrong way | Press **Discard**, and click the part on the side that really touches the model. |
| The part is nearly right | Select it and press **Snap**. It settles onto the surface beside it. |
| Another part is in the way | Untick that part in the list on the left. Tick it again when you are done. |
| The spot is inside the model | Move the **Spread parts** slider below the model, or hide the parts that cover the spot. |
| A part marked **Check!** is in the wrong place | Select it and press **Next place** to see the next place where it fits, or show the spot with the two clicks above. |
| Several parts already hang together | Select all of them with Ctrl and click. They move as one piece. |
| It still does not fit | Move and turn the part with the numbers under **Move by hand**, then press **Snap**. |

Press **Accept place** when you have looked at a part marked **Check!** and it is right.

## A picture can help

If you have a picture of the finished print, press **Reference pictures...** and choose it. The app then uses the colors and the
outline to find places that the shapes alone do not settle. Many 3MF files already hold such a picture, and the app uses it by itself.
The picture stays on your computer.

## Turn the message off

Tick **Do not show this again** in the message, or untick **Show a message when parts are left over** in the **Options** tab.
You can always open this page from the **Help** menu: **How to place a part by hand (website)**.
