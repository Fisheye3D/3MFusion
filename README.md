# 3MFusion

**Split. Separate. Reassemble.**

> [!WARNING]
> **3MFusion is in BETA (version 0.6.1).** Expect bugs. Keep your original files, and look at every result in your slicer before you print it. Testers are very welcome: [report a problem](https://github.com/Fisheye3D/3MFusion/issues/new/choose).

3MFusion turns a painted multicolor 3MF model into separate solid parts, one per color, that you can print one filament at a time and assemble. It also assembles models that come as separate parts, from anywhere: a multi-part 3MF, or a set of STL or OBJ files. They do not have to be split with 3MFusion. It is a free desktop app that works entirely on your computer: no account, no upload, no telemetry.

![A painted mushroom lantern split into five solid parts](docs/guide/split-apart.png)

## Download the beta

Get the file for your system from the [releases page](https://github.com/Fisheye3D/3MFusion/releases).

| System | File | How far it is tested |
| --- | --- | --- |
| Windows 10 or 11, 64-bit | `3MFusion_Windows_Installer_V0.6.1-beta_x64.exe` | Used and tested on one Windows 11 PC |
| Mac with Apple silicon (M1 or newer), macOS 14 or newer | `3MFusion_Mac_V0.6.1-beta_AppleSilicon.dmg` | Built by GitHub. **Never tried on a real Mac** |
| Mac with Intel chip, macOS 14 or newer | `3MFusion_Mac_V0.6.1-beta_Intel.dmg` | Built by GitHub with older versions of three libraries. **Never tried on a real Mac** |
| Linux, 64-bit Intel or AMD, Ubuntu 22.04 or later | `3MFusion_Linux_V0.6.1-beta_x86_64.AppImage` | Built by GitHub. **Never tried on a real Linux PC** |
| Linux, 64-bit ARM, Ubuntu 24.04 or later | `3MFusion_Linux_V0.6.1-beta_aarch64.AppImage` | Built by GitHub. **Never tried on a real Linux PC** |

`SHA256SUMS.txt` holds the checksums of all files.

None of the files is signed, so your system will warn you the first time.

- **Windows:** press **More info**, then **Run anyway**.
- **macOS:** open the disk image and drag 3MFusion to Applications. If macOS refuses to start it, open **System Settings**, then **Privacy & Security**, and press **Open Anyway**.
- **Linux:** make the file executable with `chmod +x 3MFusion_Linux*.AppImage`, then start it.

## Help test it

[Report a problem](https://github.com/Fisheye3D/3MFusion/issues/new/choose) with your system, what you did and what happened. The messages at the bottom of the window help a lot. Reports from Mac and Linux are especially useful, and so is "it works here".

Please attach a model only if its license allows you to share it. Otherwise a link to it is enough.

**What to expect.** On 34 made-up models with a known answer, automatic assembly put all 235 parts in the right place. Version 0.5.0 was measured on a larger set of 68 and managed 440 of 470 parts. Real downloaded models are harder: some come out in several groups and need work by hand, and a match called certain can still be wrong. No printed result has been tested yet. Read the [known limitations](KNOWN-LIMITATIONS.md) and the [test report](TEST-REPORT.md).

## The complete guide

The same guide is available as a [PDF](docs/3MFusion-Guide.pdf). It was written for Windows. The app itself should look the same on the other systems.

- [1. Install, start, update and remove](#1-install-start-update-and-remove)
- [2. The first five minutes](#2-the-first-five-minutes)
- [3. The window, the mouse and the keyboard](#3-the-window-the-mouse-and-the-keyboard)
- [4. The lists of parts and colors](#4-the-lists-of-parts-and-colors)
- [5. Color Splitter: one solid part for each color](#5-color-splitter-one-solid-part-for-each-color)
- [6. Smart fill: cut off one ball, nose or button](#6-smart-fill-cut-off-one-ball-nose-or-button)
- [7. Assemble: put a model together from its parts](#7-assemble-put-a-model-together-from-its-parts)
- [8. Manual Cut: cut a part with a flat plane](#8-manual-cut-cut-a-part-with-a-flat-plane)
- [9. Connectors: pins that line up two parts](#9-connectors-pins-that-line-up-two-parts)
- [10. Repair: find and fix a broken model](#10-repair-find-and-fix-a-broken-model)
- [11. Export and print](#11-export-and-print)
- [12. Options](#12-options)
- [13. Questions and problems](#13-questions-and-problems)

### 1. Install, start, update and remove

#### What you need

A 64-bit PC with Windows 10 or 11 and a graphics driver with OpenGL 3.2 or newer. You do not need Python, an account or an internet connection. So far the app has been tested on one Windows 11 computer. Builds for macOS and Linux have not been tested.

#### Install it

1. Double-click **3MFusion_Windows_Installer_V0.6.1-beta_x64.exe**.
2. The installer has no paid signature, so Windows may show "Windows protected your PC". If you got the file from someone you trust, press **More info**, then **Run anyway**.
3. Choose whether to install it only for you, which needs no administrator rights, or for everyone on the PC.
4. Accept the license, and choose the folder or leave the suggested one.
5. Tick **Create a desktop shortcut** if you want one, then press **Install**.
6. On the last page, leave **Start 3MFusion** ticked and press **Finish**.

#### Start it

- Open the Start menu, type **3MFusion** and press Enter, or double-click the desktop shortcut. The first start can take several seconds before the window appears.
- A saved project, a file ending in **.3mfusion**, opens with a double-click.
- Your 3MF, STL and OBJ files keep opening in the program you use now. Import them from inside 3MFusion.
- This guide is in the Start menu too, as **3MFusion guide**.

#### Use it without installing

Open the **3MFusion** app folder and double-click **3MFusion.exe**. Keep the whole folder together, because the program does not start without the **_internal** folder beside it. To use it on another PC, copy the whole folder.

#### Update or remove it

- To update, close 3MFusion and run the newer installer. It replaces the old version.
- To remove it, open Windows **Settings**, then **Apps**, find 3MFusion and press **Uninstall**. Your models and projects stay where you saved them.

#### What happens to your files

Everything runs on your computer. Nothing is uploaded. A file that you import is never changed: your work goes into a project or into the files you export.

### 2. The first five minutes

Two short exercises with the samples that come with the app. They show the two main jobs: splitting a painted model, and putting parts together.

<img src="docs/guide/welcome.png" width="760" alt="The start page.">

*The start page.*

#### The start page

| Button | What it does |
| --- | --- |
| Import a painted 3MF... | Opens a 3MF, STL or OBJ file. |
| Import STL or OBJ parts to assemble... | The same, but opens the Assemble workspace. Select all parts of the model in the file window at once. |
| Open project... | Opens a .3mfusion project that you saved. |
| New empty project | Shows the empty main window. |
| Hummingbird, Lantern, Airship | Opens a sample. The first two are painted models to split. The airship is a set of parts. |
| Recent projects | The last projects you saved. Click one to open it. |

You can also drop files anywhere in the window.

#### Exercise 1: split a painted model

1. Press **Lantern** on the start page.
2. Press **Preview split** at the bottom of the right side. It may be below the edge, so scroll down.
3. Pull the **Spread parts** slider under the picture. The cap, the spots, the underside, the stem and the base come apart.
4. Press **Keep result**.
5. Press **Export**, choose **3MF with separate objects...** and save the file. Open it in your slicer.

<img src="docs/guide/split-apart.png" width="760" alt="The lantern after step 3.">

*The lantern after step 3.*

#### Exercise 2: put parts together

1. Press **New**, then **Import**, and choose the file you just exported.
2. Press **Assemble** at the top.
3. Press **Assemble automatically** and look at the preview.
4. Press **Keep result**, then **Check the assembly**.

### 3. The window, the mouse and the keyboard

<img src="docs/guide/painted.png" width="760" alt="Left: parts and colors. Middle: the model. Right: the tools of the workspace. Bottom: progress and messages.">

*Left: parts and colors. Middle: the model. Right: the tools of the workspace. Bottom: progress and messages.*

#### The bar at the top

| Button | Key | What it does |
| --- | --- | --- |
| New | Ctrl+N | Closes the project and goes to the start page. Asks first if something is not saved. |
| Open | Ctrl+O | Opens a 3MFusion project. For models, use Import. |
| Save | Ctrl+S | Saves the project: all parts, colors, positions and reference pictures. The file is for 3MFusion only. For the slicer, use Export. |
| Import | Ctrl+I | Adds 3MF, STL or OBJ files to what is already open. |
| Export |  | Saves files for the slicer, see chapter 11. |
| Undo, Redo | Ctrl+Z, Ctrl+Y | Takes back the last change, or repeats it. |
| Color Splitter, Assemble, Manual Cut, Connectors, Repair | Ctrl+1 to Ctrl+5 | The five workspaces. They change the tools on the right. Your model stays the same. |
| Options | Ctrl+6 | Settings for the mouse, the look, the speed and more, see chapter 12. |

#### The menus

| Menu | What is in it |
| --- | --- |
| File | New, Open, Recent projects, Save, Save As... (Ctrl+Shift+S, saves under a new name), Import, Export, Quit. |
| Edit | Undo and Redo. |
| View | Fit view (F) shows the whole model from the front. Switch between dark and light changes the look of the window. |
| Help | How to place a part by hand opens a page with pictures on GitHub, in your browser. Third-party licences lists the software inside the app. About 3MFusion shows the version. |

#### The mouse in the 3D picture

This is how it works at first. You can choose other buttons, for example like in your slicer, in the **Options** tab.

| Do this | What happens |
| --- | --- |
| Drag with the left button | Turns the model |
| Turn the wheel, or drag with the right button | Zooms |
| Drag with the middle button, or Shift and left drag | Moves the picture sideways |
| Ctrl and left drag | Rolls the picture |
| Click on the model | Color Splitter: selects that color area. Other workspaces: selects the part |
| Ctrl or Shift and click | Adds to the selection, or takes one out of it |
| Click beside the model | Selects nothing |
| Press F | Shows the whole model again |

#### Under the picture

<img src="docs/guide/panel-under-1.png" width="320" alt="The numbered controls explained below">

1. **Show original:** Press it to see the model before the change, press it again to see the result.
2. **Discard:** Throws the preview away. The model is as it was.
3. **Keep result:** Accepts the preview. You can still undo it.
4. **Spread parts:** Moves the parts apart on the screen, so that you can look between them. The real positions do not change.
5. **Color borders:** Shows or hides the yellow lines around the painted areas.

The first three only appear while there is a preview. While a preview is open, the other tools wait: keep or discard it first. On the right are the number of parts, triangles and colors, and the size.

#### At the bottom

- The bar shows how far the work is, with an estimate of the time left. The estimate can be far off, above all while assembling.
- **Cancel** stops the work. Nothing is changed.
- The text field keeps every message, such as warnings and where a file was saved. Read it when something did not go as expected.

#### If the app was closed without saving

Unsaved work is stored every two minutes, or as often as you set it in the Options tab. After a crash or a power cut, the next start asks whether to open the stored project.

<img src="docs/guide/light.png" width="760" alt="The light look: View, Switch between dark and light.">

*The light look: View, Switch between dark and light.*

### 4. The lists of parts and colors

<img src="docs/guide/panel-lists-1.png" width="320" alt="The numbered controls explained below">

1. **Parts.** One line for each part. Click to select it, Ctrl and click for more than one. Double-click a name to change it. Untick a part to hide it. **Fit** says how an assembled part got its place, see chapter 7.
2. **Colors and regions.** One line for each color. A region is one connected patch of a color. The small arrow opens the list of regions. Click to select, untick to hide, double-click a name to change it.
3. **All:** Selects every color.
4. **Invert:** Selects the colors that were not selected, and the other way round.
5. **Isolate:** Hides every color except the selected ones.
6. **Show all:** Shows every color and every part again.
7. **Merge selected:** Turns the selected colors into one. Select at least two. The first in the list stays.
8. **Match similar:** Merges all colors that are nearly the same, for example two whites.
9. **Tolerance.** How different two colors may be for Match similar. 0 merges only equal colors. 20 is a good start. Higher values merge more.

#### Right-click on a part

| Choice | What it does |
| --- | --- |
| Show only these | Hides all other parts. Show all brings them back. |
| Change color... | Gives the whole part one color. Paint on it is removed. |
| Duplicate | Makes a copy in the same place. Move it to see both. |
| Export as STL... | Saves only the selected parts, one STL file each. |
| Delete | Removes the parts from the project. Undo brings them back. |

> **Tip:** **Selected or not?** Most tools work on the selected parts. If nothing is selected, Splitter, Manual Cut and Repair work on all parts. Hidden parts are still in the project and are exported too. Delete what you do not want in the export.

### 5. Color Splitter: one solid part for each color

This turns a model that was painted in Bambu Studio, OrcaSlicer or PrusaSlicer into separate solid parts. You print each in its own filament and put them together, without changing filament during the print.

#### Step by step

1. Import the painted 3MF and choose **Color Splitter**.
2. Look at the list of colors. If one color is there twice, select both and press **Merge selected**.
3. Optional: smooth jagged borders with **Preview smoother borders**, then keep the result.
4. Choose the **Method** and the **Clearance**.
5. Press **Preview split**. Most models take half a minute to two minutes. A very detailed one, with a million triangles or more, can take five minutes or longer, because every painted detail is followed exactly. You can use other programs meanwhile.
6. Pull **Spread parts** and turn the model to look at every part. Read the checks under the button.
7. Press **Keep result** and export.

#### What happens to small details

The paint in your file is law. The split follows every painted border exactly, also strokes that are thinner than the cutting step, and the outside of the model keeps its shape. Nothing is merged or left out on its own.

- If painted areas are narrower than the 0.4 mm line of a common nozzle, the app keeps them and tells you, because a slicer may leave them out when you print.
- You decide with **Smallest detail**: at 0 everything is kept. With 0.4, areas that are nowhere as wide as 0.4 mm take the color around them. The messages list what was changed.
- If an area cannot be split, the app names it and shows the place. It never drops one silently. Some models have razor-thin slivers with nothing behind them, smaller than 0.2 square millimeters. No solid can be made of those, so they take the color around them, and each one is listed with its place. Spots that lie buried in folds of the model, where nobody sees them, are only counted.

#### Which method?

| Method | What you get | Good for |
| --- | --- | --- |
| Through the body | The parts fill the whole model and meet inside. They follow the paint, so some cannot be pushed together after printing. | Large areas: a hat, a shirt, a stem |
| Shallow inlay | Each color becomes a thin piece in a pocket, as deep as Depth. | Spots, letters, patterns, eyes |
| Straight in one direction | Pieces with straight walls that pull straight out. Areas that cannot be reached from that side are reported. | Pieces you push in after printing, on one side of the model |

#### 1. Clean up the borders

<img src="docs/guide/panel-split-1.png" width="320" alt="The numbered controls explained below">

1. **Smoothing:** How strongly jagged borders are smoothed. Wiggles shorter than about twice this length disappear. 1 mm is a good start.
2. **Push or pull:** Makes the selected color larger with a positive value, smaller with a negative one. Select a color first. The limit is 1.5 times the smoothing.
3. **Preview smoother borders:** Smooths the selected colors, or all of them when none is selected. Only the paint changes, not the shape.
4. **Paint brush:** Switch it on, select exactly one color on the left, and drag over the model to paint with it. Switch it off to turn the model again.
5. **Brush size.** The radius of the brush.

#### Pick an area by its shape

Smart fill is explained step by step in the next chapter.

<img src="docs/guide/panel-split-2.png" width="320" alt="The numbered controls explained below">

1. **Smart fill:** Switch it on, then click on the model. The selection spreads until it meets a crease.
2. **Angle:** How sharp a crease must be to stop the selection. A small angle picks a small area, a large one more. At the far right, everything connected is picked.
3. **Ignore bumps under:** Fine texture smaller than this, such as knitting or fur, does not stop the selection. Auto suits the size of the part.
4. **Stop at outer edges too:** For boxes and other shapes with sharp outer edges. Without it, only creases that go inwards count.
5. **Cut it off as its own part:** Makes the picked area a solid part. It uses the method, depth, clearance and quality below.
6. **Paint it:** Gives the picked area the color that is selected on the left. After that you can split by color.

#### 2. Choose how to cut, 3. Preview and check

<img src="docs/guide/panel-split-3.png" width="320" alt="The numbered controls explained below">

1. **Method:** See the table on the page before.
2. **Depth:** How far the pieces reach into the model. Not used for Through the body. For eyes and spots, 2 mm is a good start.
3. **Pull out towards:** The side to which the pieces come out. Only for Straight in one direction. **The current view** means towards you, as you see the model now.
4. **Clearance:** The gap between the parts, in total. 0 is an exact fit for gluing or for printing in one go. 0.1 to 0.2 mm suits many printers for parts that you put together later.
5. **Quality:** How finely the cut faces are made: 0.6, 0.35 or 0.2 mm. Standard is right for most models. The outside always keeps its exact shape.
6. **Smallest detail:** 0 keeps every painted detail, however small. That is the normal setting. See What happens to small details.
7. **Make every region its own part:** Every patch becomes a part. 13 spots become 13 parts. Without it, all spots of one color are one part.
8. **Split off only what is selected:** Splits off only the colors or regions you selected. The rest stays together.
9. **Preview split:** Does the work and shows the result. Nothing changes until you press Keep result.

#### What the checks mean

| Line | Meaning |
| --- | --- |
| closed solids | Every part is watertight, so a slicer can print it. |
| Volume before and after | The two should match. With a clearance, the removed volume is listed on its own line. |
| Missing, overlapping, extra | Material that got lost, is there twice, or was added. Should be close to 0. |
| Outside surface moved | How far the visible surface changed. Should be 0. |
| Color borders are within | How exactly the cut follows the paint. |
| Triangle pairs cross each other | Places where the surface runs through itself. Many downloaded models have thousands of them, and slicers usually cope. The app says how many the model had before the split, and how many are new. It does not delete them, because that could remove a part of the model. |
| Painted surface lies in no part | Only shown when more paint got lost than tiny specks. The preview then counts as failed. |

If a check fails, the preview says so. Look at the messages, then try a finer quality, smoother borders or another method.

### 6. Smart fill: cut off one ball, nose or button

Use this when a shape has the same color as what is around it, or no color at all. In this example, one green ball is cut off the green base.

1. In **Color Splitter**, press **Smart fill**.
2. Click on the ball. The picked area lights up, and the messages say how large it is.

<img src="docs/guide/smartfill.png" width="760" alt="One click picked just this ball.">

*One click picked just this ball.*

3. Move **Angle** until the whole ball is picked and nothing else.
4. Is something missing? Hold **Ctrl** and click on it. Is too much picked? Hold **Ctrl** and click there to take it away.
5. Press **Cut it off as its own part**.
6. Press **Keep result**. The ball is now a part of its own in the list. Right-click it to change its color or to export only this part.

<img src="docs/guide/smartfill-cut.png" width="760" alt="The ball as a part of its own.">

*The ball as a part of its own.*

#### If it does not pick what you want

| Problem | Try this |
| --- | --- |
| Only a small patch is picked | Raise Angle. On knitted or furry models, raise Ignore bumps under. |
| The whole model is picked | Lower Angle. |
| It runs over the edge of a box | Tick Stop at outer edges too. |
| There is no crease at all | The app cannot know where the shape ends. Use the Paint brush instead, then split by color. |

### 7. Assemble: put a model together from its parts

Many downloads hold the parts lying next to each other on the plate. This workspace finds out how they belong together. The model does not have to be split with 3MFusion. The parts stay separate objects. Nothing is fused.

#### Step by step

1. Import the 3MF, or all STL files of the model at once. Many files hold more than one version, see What the app reads in the file.
2. Choose **Assemble** at the top. To see what the file holds before you start, press **Choose objects...**, explained below.
3. Leave both boxes under **1. Put together** ticked.
4. Select nothing, so that all parts are used, and press **Assemble automatically**. If the app finds objects that do not belong to the figure, it shows the list of objects first. A few parts take seconds. A detailed model with 20 to 40 parts takes one to six minutes on a fast PC. One with 75 parts took 15 minutes. With more parts, or on a slower PC, it takes longer: the app looks for the right place, not for the quickest one. A graphics card is used when it helps, but is not needed. You can use other programs meanwhile.
5. Turn the preview and look at every part. Uncertain parts have an orange frame.
6. Press **Keep result**.
7. Work through the parts that are not certain, see the next pages.
8. Press **Check the assembly** to look for overlaps and to get the building order.

<img src="docs/guide/loose.png" width="760" alt="Before: five loose parts.">

*Before: five loose parts.*

<img src="docs/guide/assembled.png" width="760" alt="After one press of Assemble automatically.">

*After one press of Assemble automatically.*

#### What the app reads in the file

A 3MF file says more than the shapes. The app reads all of it before it starts, and checks every hint against the shapes.

| In the file | How it is used |
| --- | --- |
| Stored positions | If the designer's program saved how the parts belong together, that place is tried first. It is used only when the surfaces really meet there. |
| Cuts made in the slicer | When a part was cut in Bambu Studio or OrcaSlicer, the file notes which halves and which pins belong together. They go back exactly where the cut was. |
| The whole figure | Some files hold the finished figure in one piece beside the loose parts. It stays out of the assembly, because you do not need it, and is marked **Not used**. Its shape helps to place the loose parts. |
| Two versions of a thing | A chair in one piece and the same chair in halves, or a base with and without letters: one is used, the other is marked **Not used**. The same goes for a painted object for a printer with AMS or MMU beside the same thing in single-color parts. |
| A rough view of the figure | In many files the slicer's assembly view shows the parts a few millimeters apart, like a drawing. When the parts already placed agree with that view, the app looks for the others close to where it has them. |
| Names and plates | A name such as connector, dowel, optional or no AMS is a hint. The shape decides. |

#### The list of objects: choose what belongs to your figure

Before the search, the app sorts everything in the file. When something should be left out, it opens this list, so that you can decide. **Choose objects...** opens it at any time.

<img src="docs/guide/objects.png" width="760" alt="A file with the loose parts and the complete figure. The complete figure is not ticked.">

*A file with the loose parts and the complete figure. The complete figure is not ticked.*

| What it is | Meaning | At first |
| --- | --- | --- |
| Part | Belongs to the figure, as far as the file tells. | Used |
| Connector | A pin, a dowel or another loose connector. | Used, as soon as a hole for it is found |
| Another version | The same thing once more, for example for a printer with AMS, or a second base. | Not used |
| Complete figure | The whole figure in one object. | Not used |
| Optional | The file calls it optional or an alternative. | See the tick |
| Printed note | A note to the person who prints it, such as a sign with the filament colors. | Not used |
| Leftover | A second copy that lies on no plate. | Not used |

1. Click a line to see that object in the 3D picture. The last column says how the app knows what it is.
2. Tick what you want to put together, and take the tick away from the rest. **As suggested** brings the app's own choice back. **All** and **None** tick everything or nothing.
3. Press **Put the ticked ones together**.

Nothing is deleted. What you leave out stays beside the model and is marked **Not used**. To build the other version, open the list again and swap the ticks. If a complete figure is all you need, you do not have to assemble anything: export it as it is.

#### When parts are left over

3MFusion cannot always place every part. Some parts touch the model only a little, or fit in many spots equally well. Then this message appears:

<img src="docs/guide/left-over.png" width="760" alt="The message after an automatic assembly that left a part over.">

*The message after an automatic assembly that left a part over.*

- **Got it** closes the message. Then press **Keep result** and place the part with two clicks, see **Show the app where a part goes** in this chapter.
- **Open the directions (website)** opens the same steps with pictures on GitHub, in your browser. Nothing is opened before you press it. You find it again in the Help menu.
- **Do not show this again** switches the message off. The Options tab switches it on again.

The message does not appear when only possible extras or other versions are left, such as spare dowels or a second chair.

#### How sure is the app? The Fit column

After you keep the result, the **Fit** column in the list of parts shows how each part got its place, and how sure the app is. Rest the mouse on it to read the reason, the size of the touching surface and the neighbors.

| Fit | Meaning | What to do |
| --- | --- | --- |
| Base | The part to which the others were fitted. | Nothing. |
| Saved 97 % | The place came from the file and agrees with the shapes. | A quick look. |
| Matched 99 % | The surfaces fit each other. | A quick look. A certain place can still be wrong, though rarely. |
| Connector 95 % | Connector holes with the same number line up. | A quick look. |
| Check! 60 % | A best guess. It has an orange frame. | If it is right, press Accept place. If not, press Next place or show the spot by clicking. |
| No place | Nothing fitted well enough. | Place it by hand. It may also be a spare part that does not belong in the figure. |
| Extra? | A possible extra without a place: a dowel, a second copy, or another version of a part. Rest the mouse on it to read why. | Look whether your figure needs it. Nothing is hidden or removed, and you can still place it by hand. |
| Not used | Left out before the search: another version, the complete figure, a printed note, or something you unticked. Rest the mouse on it to read why. | Nothing. Choose objects... changes it. |
| By hand | You accepted the place. | Nothing. |

#### Fix a part that is wrong

1. Click the part to select it.
2. Press **Next place** to see the next place where it fits. Press it again for the one after that. This works when the search found more than one place.
3. None of them is right? Use **Click where it goes...**, below.
4. Is it nearly right? Press **Snap**.
5. Still wrong? Move and turn it by hand, see the end of this chapter.
6. Press **Accept place** if it is still marked Check!

> **Tip:** If a model comes out in several groups, start with the groups. Select all parts of the small group with Ctrl and click, then use Click where it goes. The whole group moves together.

#### Show the app where a part goes

1. Press **Click where it goes...** The button then says **Click the part, where it will touch**.
2. Click the part, on the side that will touch the model. It turns see-through, and the button says **Now click the spot where it goes**. If you selected the part before step 1, this step is skipped.
3. Click the spot on the model. The app tries to fit the part there and shows a preview.
4. Press **Keep result**, or **Discard** and click another spot.

<img src="docs/guide/aim-1.png" width="760" alt="Step 1. The stem lies beside its base. The other parts are hidden to make it easier.">

*Step 1. The stem lies beside its base. The other parts are hidden to make it easier.*

<img src="docs/guide/aim-2.png" width="760" alt="Step 2 is done: the stem was clicked at its lower end.">

*Step 2 is done: the stem was clicked at its lower end.*

<img src="docs/guide/aim-3.png" width="760" alt="Step 3: one click on the base, and the stem stands in its place.">

*Step 3: one click on the base, and the stem stands in its place.*

#### 1. Put together: every button

<img src="docs/guide/panel-assemble-1.png" width="320" alt="The numbered controls explained below">

1. **Add files...:** Imports more parts into the same project.
2. **Use positions saved in the file:** 3MF projects often remember how the parts belong together. Each saved place is checked against the shapes. Untick it if the file holds wrong positions.
3. **Try every rotation when needed (slower):** Finds parts that lie turned on the plate. Untick it only if all parts already stand the right way round.
4. **Assemble automatically:** Places all parts, or only the selected ones when you selected two or more.
5. **Choose objects...:** Lists everything the file holds and lets you tick what belongs to your figure, see The list of objects in this chapter.
6. **Fit selected:** Searches the best place for the selected part on the visible parts. Hide parts it does not belong to.
7. **Snap:** Settles a part that is already close onto the surface beside it.
8. **Click where it goes...:** You show the spot, the app does the exact fit.
9. **Fit connectors:** For models that were cut in a slicer with numbered connectors. Lines up the holes with the same number.
10. **Next place:** Shows the next place where the selected part also fits.
11. **Restore positions:** Puts the selected parts back where they were after the import.
12. **Accept place:** Marks a part with Check! or No place as looked at by you.
13. **Reference pictures...:** Shows or hides the picture panel. If there is no picture, it lets you choose one.

Below these buttons, a note says which pictures the app has. If something is not settled, another button appears there, such as **Add a picture of the finished print...**, **Use the picture for all uncertain parts** or **Turn the model to the picture**. It does what it says.

#### Reference pictures

Many 3MF files already bring pictures of the finished model. The app uses them on its own after the search, to choose when a part fits in several places. If there is none, add a photo. A picture is only a hint. It does not make the search faster, and it cannot place a part that fits nowhere.

<img src="docs/guide/panel-picture-1.png" width="320" alt="The numbered controls explained below">

1. **&lt;:** The picture before.
2. **>:** The next picture.
3. **Add...:** Loads one or more pictures. Best is a photo of the whole print in front of a plain background.
4. **Remove:** Takes this picture out of the project. The file on your disk stays.
5. **Fit:** Shows the whole picture after you zoomed in with the wheel.
6. **Mark the model:** Press it and drag a box around the model in the picture. Do this when the background is busy.
7. **Find this view:** Turns your model to the side that the picture shows, and says how well the outline and the colors agree. Useful to compare both by eye.
8. **Choose by picture:** For an uncertain part with several possible places: takes the one that looks most like the picture. If no part is selected, it does this for all uncertain parts.

#### 2. Check: every button

<img src="docs/guide/panel-assemble-2.png" width="320" alt="The numbered controls explained below">

1. **Check the assembly:** Looks at all visible parts: overlaps, touching surfaces, how each part can be put in, and a building order. It changes nothing.
2. **Show collisions:** Marks places where two parts overlap with red dots.
3. **Show mating surfaces:** Marks surfaces that touch with green dots.
4. **See through the other parts:** Makes everything see-through except the selected part.
5. **Building order.** The order in which to put the printed parts together. Click a step to see its way in as an arrow. **[push]** means that it needs a push or a snap. **[BLOCKED]**, in red, means that no straight way in was found.
6. **Way in.** Pull this slider to move the chosen part out and in, on the screen only.
7. **Save report...:** Saves the check as a text file, with every part, its place and the reasons.

<img src="docs/guide/check.png" width="760" alt="The stem on its way in. The other parts are see-through.">

*The stem on its way in. The other parts are see-through.*

| Line in the result | Meaning |
| --- | --- |
| Separate assemblies: 1 | All parts form one figure. With 2 or more, some groups are not connected. |
| Mating surfaces | How many pairs of parts touch, and over what area. |
| Collisions | Pairs of parts that take up the same space, with the shared volume. Under 1 mm³ is often harmless. More needs a look. |
| Ways in | How many parts slide in freely, need a push, or are blocked. |

#### 3. Make room: when parts are too tight or blocked

This removes a little hidden material, so that printed parts go together. Everything within 0.6 mm of a visible surface stays as it is. A change that would show on the outside is refused.

<img src="docs/guide/panel-assemble-3.png" width="320" alt="The numbered controls explained below">

1. **Mode:** **No modification**: off. **Surface clearance**: a small gap along hidden touching faces. **Hidden interference relief**: opens a hidden way for a part that cannot be put in. **Manual clearance**: like surface clearance, with your own values.
2. **Preset:** How wide the gap is, from 0.10 to 0.50 mm. 0.10 to 0.20 mm suits most printers. Choose Custom to type your own values.
3. **Mating faces:** The gap between faces that meet head on. Only with Custom.
4. **Connectors:** The gap along walls that slide past each other, such as pegs. Only with Custom.
5. **Preview the change:** Shows the result. Nothing changes until you keep it.
6. **Restore original component:** Gives the selected parts their full shape back, also later.

1. Press **Check the assembly**.
2. Select the part that is too tight or blocked.
3. Choose the mode and a preset, and press **Preview the change**.
4. Read how much was removed, then press **Keep result**.
5. Check the assembly again.

#### Move by hand, Line up, Change

These buttons work on the parts you selected. Select them first.

<img src="docs/guide/panel-assemble-4.png" width="320" alt="The numbered controls explained below">

1. **Move X:** How far to move to the right. A negative value moves to the left.
2. **Move Y:** How far to move to the back.
3. **Move Z:** How far to move up.
4. **Move:** Moves the selected parts by these distances. Press it again to repeat.
5. **Turn about X:** The angle for tipping forward or back.
6. **Turn about Y:** The angle for tipping to the side.
7. **Turn about Z:** The angle for turning on the plate.
8. **Turn:** Turns the selected parts together about their shared center, first X, then Y, then Z.
9. **Centre X:** Lines up the selected parts, left to right, with the center of the first one in the list.
10. **Centre Y:** The same, front to back.
11. **Centre Z:** The same, up and down.
12. **Drop to plate:** Puts the lowest point of the selection on the plate, at height 0.
13. **Scale:** Makes the selected parts larger or smaller by the value beside it. Scaled parts may no longer fit the others.
14. **Scale value.** 100 % is the size now. 200 % is double.
15. **Color...:** Gives the selected parts one color. Paint on them is removed.
16. **Duplicate:** Copies the selected parts in the same place.
17. **Delete:** Removes the selected parts. Undo brings them back.
18. **Fuse into one solid...:** Joins the selected parts for good into one solid in one color. To print several colors, do not fuse. Use the combined 3MF export instead.

> **Tip:** The small arrows in the corner of the picture show the directions: X, Y and Z.

### 8. Manual Cut: cut a part with a flat plane

Use this when a part is too large for your printer, or prints better in two halves. Both sides get closed faces.

1. Choose **Manual Cut**. Select the part to cut. If nothing is selected, all parts are cut.
2. Choose the direction with **Plane across**. The green plane shows where the cut will be.
3. Move the slider until the plane is in the right place, or type a **Position**.
4. Press **Preview cut**, look at the result with **Spread parts**, and press **Keep result**.

<img src="docs/guide/panel-cut-1.png" width="320" alt="The numbered controls explained below">

1. **Plane across:** **X** cuts into left and right, **Y** into front and back, **Z** into top and bottom.
2. **Tilt:** Leans the plane, from -89 to 89 degrees. 0 is straight.
3. **Position:** The exact place of the cut in mm.
4. **Slider.** The same, by dragging from one end of the part to the other.
5. **Keep:** **Both sides** gives two parts. **Upper side** or **Lower side** throws the other half away. Upper is the side with the larger number: right, back or top.
6. **Preview cut:** Shows the result. Nothing changes until you keep it.

<img src="docs/guide/cut.png" width="760" alt="The plane through the envelope of the airship.">

*The plane through the envelope of the airship.*

<img src="docs/guide/cut-preview.png" width="760" alt="The two halves, spread apart.">

*The two halves, spread apart.*

### 9. Connectors: pins that line up two parts

Pins on one part and matching sockets in the other keep two halves in line while you glue them.

1. Put the two parts where they belong. They must touch, for example the two halves of a cut.
2. Choose **Connectors** and select exactly these two parts, with Ctrl and click.
3. Set the number, width and length of the pins.
4. Press **Preview pins**. The app finds spots where both parts are thick enough.
5. Pull **Spread parts** to look at them, then press **Keep result**.

<img src="docs/guide/panel-connectors-1.png" width="320" alt="The numbered controls explained below">

1. **Shape:** **Round** pins are easy to print. **Square** ones also keep a single pin from turning.
2. **Pins:** How many, from 1 to 12. Two are enough to stop the parts from turning.
3. **Width:** How thick a pin is, in mm. Thin parts need thin pins.
4. **Length:** How far a pin reaches into the other part.
5. **Clearance:** How much wider the socket is than the pin. Use the fit test to find your value.
6. **Wall:** How much material must stay around a socket.
7. **Put the pins on the other part:** Swaps pins and sockets. Otherwise the pins go on the part that is higher in the list.
8. **Preview pins:** Shows the result. Nothing changes until you keep it.
9. **Export fit test...:** Saves a small strip with six sockets and one pin.

<img src="docs/guide/pins.png" width="760" alt="The two halves of the envelope with two pins and sockets.">

*The two halves of the envelope with two pins and sockets.*

#### Find the right clearance with the fit test

1. Set the **Width**, **Length** and **Shape** you want to use, and press **Export fit test...**
2. Print the strip and the pin with the filament and settings of your model.
3. Try the pin in the sockets. The notches at the edge count them.
4. Use the clearance of the socket that holds the pin well without force.

| Notches | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Clearance | 0.10 mm | 0.15 mm | 0.20 mm | 0.25 mm | 0.30 mm | 0.40 mm |

The same value is a good start for **Clearance** in the Color Splitter and for **Make room** in Assemble.

#### If no pins can be made

| Message | What to do |
| --- | --- |
| have no mating faces | The parts do not touch. Assemble them first. |
| no spot where both parts are thick enough | Choose a smaller width, length or wall. |
| The mating face wraps around | The parts could not be pushed together with pins. Leave them out. |
| The pins would collide | Try other sizes, or tick Put the pins on the other part. |

### 10. Repair: find and fix a broken model

A slicer needs closed models. This workspace finds holes and other faults, and mends them. If a split, cut or export complains about a part, start here.

1. Choose **Repair**. Select a part, or nothing to look at all of them.
2. Press **Inspect**. Faults appear in the list, and as red dots on the model.
3. Click a fault in the list to look at it.
4. Press **Preview repair**, and **Keep result** if it looks right.
5. Press **Inspect** again.

<img src="docs/guide/repair.png" width="760" alt="A shell with a hole. The app found it and marked its border.">

*A shell with a hole. The app found it and marked its border.*

<img src="docs/guide/repair-done.png" width="760" alt="The preview of the repair: the hole is closed.">

*The preview of the repair: the hole is closed.*

| Word in the result | Meaning |
| --- | --- |
| Closed solid | Ready to print. |
| Open edges | There is a hole. |
| Non-manifold edges | More than two faces meet at one edge. |
| Flipped edges | A face looks inwards instead of outwards. |
| Degenerate or duplicate faces | Faces without area, or two in one place. |
| Shells, tiny fragments | How many separate pieces the part has, and crumbs among them. |
| Self-crossings | The surface runs through itself. |

#### Every button

<img src="docs/guide/panel-repair-1.png" width="320" alt="The numbered controls explained below">

1. **Inspect:** Looks for faults and writes the result below the list. It changes nothing.
2. **Faults.** Click one to turn the view to it.
3. **Save diagnostics...:** Saves every fault with its place to a text file.
4. **Largest hole:** Larger holes are left open and reported, because closing them could be wrong, such as an open bottom.
5. **Preview repair:** Joins loose edges, removes bad and double faces, turns faces the right way round and fills holes.
6. **Allowed change:** For Simplify: how far the surface may move. 0.02 mm cannot be seen in a print.
7. **Preview simplify:** Makes a heavy model lighter by using fewer triangles.
8. **Step:** For Rebuild: the size of the smallest detail that is kept. Smaller is finer and slower.
9. **Preview rebuild:** Makes a whole new surface. The last resort for models that cannot be mended. Details smaller than the step are lost.

### 11. Export and print

<img src="docs/guide/export.png" width="760" alt="The Export menu.">

*The Export menu.*

| Choice | What you get | Use it when |
| --- | --- | --- |
| Combined 3MF, parts kept together... | One object made of all parts, in place, each with its filament number | You print the whole model in one go with several filaments |
| 3MF with separate objects... | One file, each part an object of its own, in the same positions | You print the parts one by one, in one filament each |
| One STL per part... | A folder with one STL for each part. STL holds no color. | Your slicer or a friend needs STL |
| One 3MF per part... | A folder with one 3MF for each part, with its color | You want a file for each part |
| ZIP of STL files... | The same STL files in one ZIP | You send them to someone |
| ZIP of 3MF files... | The same 3MF files in one ZIP | You send them to someone |

If a part is not a closed solid, the app warns you before it exports. Press No, and go to Repair.

#### In the slicer

1. Open the exported 3MF as a project, or import it.
2. For separate objects, use the slicer's own function to arrange them on the plate, and lay each part on a flat side.
3. Check the filament of each part.
4. Print settings are not in the file. Choose your printer, filament and quality in the slicer.

The exports were read back and checked with the command line of Bambu Studio 2. The window of Bambu Studio was not tested with this version.

#### Put the printed parts together

1. Print the fit test or one small part first, and see whether the clearance is right.
2. Open your project, choose **Assemble** and press **Check the assembly**. Keep the **Building order** on the screen, or press **Save report...** and print the list.
3. Remove supports and stringing from the faces that touch.
4. Put the parts together in the listed order, without glue at first. For each step, the arrow and the slider show from which side the part goes in.
5. Parts with **[push]** need some force. Parts marked **[BLOCKED]** may need to be tilted by hand. If that does not work, use **Make room** and print them again.
6. If everything fits, take it apart and glue it in the same order.

### 12. Options

The last tab at the top holds the settings. Every change works at once and is remembered for the next start. The app works well without changing anything here.

<img src="docs/guide/panel-options-1.png" width="320" alt="The numbered controls explained below">

1. **Mouse buttons:** Which buttons turn, move and zoom the view. **3MFusion**: left turns, middle moves, right zooms. **Like Bambu and Orca**, the slicers Bambu Studio and OrcaSlicer: left turns, right moves. **Left moves, right turns**: the other way round. **Like Blender**: middle turns, Shift and middle moves, and the left button only selects. The line below the list says what each button does.
2. **Keep the model upright while turning:** Ticked, the model turns like on a turntable and never tips over. Without it, it turns freely in every direction.
3. **Turn the wheel the other way to zoom:** Swaps zooming in and out, if the wheel feels wrong to you.
4. **Zoom towards the mouse pointer:** Ticked, the spot under the pointer stays in place while you zoom. Without it, the middle of the picture does.
5. **Turning speed:** How far the model turns when you drag. 100 % is normal, 200 % is twice as far.
6. **Zoom speed:** How much one step of the wheel zooms.
7. **Colors:** The dark or the light look of the window. Your model keeps its own colors.

<img src="docs/guide/panel-options-2.png" width="320" alt="The numbered controls explained below">

1. **Processor threads:** How many threads of your processor the app may use. Fewer leave more power for other programs, but the work takes longer. The result stays the same.
2. **Use the graphics card to assemble:** Part of the search runs on the graphics card. On three of four test models that saved 8 to 24 percent of the time, on the fourth it was a little slower. The certain places were the same with and without it. A guess can come out differently. Switch it off when the screen stutters while assembling, or when the graphics driver causes trouble. Without a suitable card the app uses the processor by itself.
3. **Show a message when parts are left over:** The message after an automatic assembly that explains how to place the remaining parts.
4. **Flash the taskbar when long work is done:** Only when the work took longer than 20 seconds and you are using another program.
5. **Save a recovery copy:** How often unsaved work is stored, in case the computer stops. The copy stays on your computer. With Never, nothing can be recovered after a crash.
6. **Reset all options:** Puts everything on this page back to how it was after the installation. Your projects are not touched.

### 13. Questions and problems

| What you see | What to do |
| --- | --- |
| A part I need was not used | Press Choose objects..., tick it, and put the ticked ones together again. |
| A part is called a guess because it cuts into its neighbor | The file has it there, or it fits nowhere better, but it overlaps a little. Look at it from all sides. If it is right, press Accept place. Make room can remove the overlap inside. |
| Rings, lids or loose pieces get no place | Parts that lie in each other with a lot of play leave no trace that the app could follow. Place them by hand. |
| I want to report a problem | Press Save report... in Assemble, or copy the messages at the bottom. Open an issue on the GitHub page of 3MFusion and describe what you did, the version, your system, and what you expected. Attach a model only if you may share it. |
| Assembling takes very long | The time grows with the number of parts and their detail, and the app takes the time it needs to be right. Delete parts you do not need, or select only the parts of one figure before you start. Cancel stops the search. |
| Splitting takes very long | Models with a million triangles or more take minutes, because every painted detail is kept. Draft quality is faster and keeps the outside and the borders just as exact. |
| The model comes out in several groups | Select all parts of one group and use Click where it goes. Groups that touch each other only a little often need this. |
| Two equal parts changed places | They are the same shape, so it makes no difference for the print. |
| A left and a right part look alike | When both fit each other's place as well, the app marks them Check! and does not decide. If they are the wrong way round, place each with Click where it goes. |
| A part called certain is wrong | This happens, though rarely. Select it, then press Next place or use Click where it goes. |
| A part sits a little off | Select it and press Snap. |
| I cannot press the tools | A preview is open. Press Keep result or Discard. |
| I cannot turn the model | The Paint brush is on: switch it off. Or Mouse buttons in the Options tab is set to Like Blender, where the left button only selects. |
| A click selects a color instead of a part | That is how the Color Splitter works. Click the part in the list, or change to another workspace. |
| Parts are missing on the screen | Press Show all under the list of colors. |
| Nothing was split | The model needs at least two painted colors. If Split off only what is selected is ticked, select some of the colors, but not all. |
| The split says that the model is open | Go to Repair, press Inspect, then Preview repair. |
| Printed parts cannot be pushed together | Split again with Straight in one direction, or use Make room. |
| The colors of the file are missing | STL files hold no colors. Colors from texture images are not read. |
| The scale is wrong | STL files hold no units. The app takes them as millimeters. Use Scale: a model in inches needs 2540 %. |
| I want to start again | Undo goes back step by step. Restore positions brings the parts back to where they were after the import. The file you imported is unchanged. |

#### Words used in this guide

| Word | Meaning |
| --- | --- |
| Part | One solid piece in the list. It can have one or more colors. |
| Region | One connected patch of a color. |
| Mating surface | The faces where two parts touch. |
| Clearance | A small gap, so that printed parts go together. |
| Solid | A closed shape without holes, ready to print. |
| Preview | A result that you have not accepted yet. |
| Triangles | The small flat pieces a 3D model is made of. More means more detail. |

## For developers

With Python 3.13:

```
python -m venv .venv
.venv/Scripts/python -m pip install --no-deps -r requirements.lock
.venv/Scripts/python -m pip install --no-deps -e .
.venv/Scripts/3mfusion
```

On macOS and Linux use `.venv/bin` in place of `.venv/Scripts`.

- [Install, build and sign](docs/INSTALL.md)
- [Architecture, and which library does what](docs/ARCHITECTURE.md)
- [File formats and compatibility](docs/FORMATS.md)
- [Test report](TEST-REPORT.md)
- [Known limitations](KNOWN-LIMITATIONS.md)
- [Roadmap](docs/ROADMAP.md)

The three sample models are original designs made by [code in this repository](src/threemfusion/samples/build.py).

## License

**Free to use, change and share, but not to sell.** 3MFusion is under the [MIT License with the Commons Clause](LICENSE). The source is open for everyone to read, but because of that condition it is not "open source" in the usual sense. You may sell prints that you make with it, as far as the license of the model allows.

The libraries it uses keep their own licenses. They are listed in [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).
