"""The user guide as HTML, from the texts below and the pictures of guide_pictures.py.

make_guide.py PICTURES OUT.html [PAGES.json]

controls.json lists every button, box, slider and list the app shows. When one of them is not
explained here, or has another name than here, this script stops instead of leaving it out."""
import json, re, shutil, sys
from pathlib import Path

pics, out = Path(sys.argv[1]), Path(sys.argv[2])
pages = json.loads(Path(sys.argv[3]).read_text("utf-8")) if len(sys.argv) > 3 else {}
controls = json.loads((pics / "controls.json").read_text("utf-8"))
(out.parent / "guide").mkdir(exist_ok=True)
body, toc, seen = [], [], set()


def pic(name, text="", width=100):
    shutil.copy(pics / (name + ".png"), out.parent / "guide" / (name + ".png"))
    body.append('<figure><img src="guide/%s.png" style="width:%d%%">%s</figure>' % (name, width, "<figcaption>%s</figcaption>" % text if text else ""))


def chapter(title):
    toc.append(title)
    body.append('</section><section><h2>%d. %s</h2>' % (len(toc), title))


def p(*t): body.extend("<p>%s</p>" % x for x in t)
def h(t): body.append("<h3>%s</h3>" % t)
def tip(t): body.append('<div class="tip">%s</div>' % t)
def steps(*t, start=1): body.append('<ol start="%d">%s</ol>' % (start, "".join("<li>%s</li>" % x for x in t)))
def dots(*t): body.append("<ul>%s</ul>" % "".join("<li>%s</li>" % x for x in t))
def table(head, *rows, wide=False): body.append(("<table class=wide>" if wide else "<table>") + "<tr>%s</tr>%s</table>" % ("".join("<th>%s</th>" % x for x in head), "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % x for x in r) for r in rows)))
def page(): body.append('<div class="page"></div>')


def panel(name, k, *texts, below=False):
    """A numbered picture beside the explanation of every number."""
    have = controls[name][k - 1]
    assert len(have) == len(texts), (name, k, len(have), len(texts))
    for (kind, label), (title, _) in zip(have, texts):
        assert not label or label == title.replace("&lt;", "<").replace("&gt;", ">"), (name, k, label, title)
    seen.add((name, k))
    f = "panel-%s-%d" % (name, k)
    shutil.copy(pics / (f + ".png"), out.parent / "guide" / (f + ".png"))
    body.append('<div class="panel%s"><img src="guide/%s.png"><ol class="keys">%s</ol></div>' % (" below" if below else "", f, "".join("<li><b>%s</b> %s</li>" % (a if a[-1] in ".:" and a[-3:] != "..." else a + ":", b) for a, b in texts)))


# ------------------------------------------------------------------ 1
chapter("Install, start, update and remove")
h("What you need")
p("A 64-bit PC with Windows 10 or 11 and a graphics driver with OpenGL 3.2 or newer. You do not need Python, an account or an internet connection. So far the app has been tested on one Windows 11 computer. Builds for macOS and Linux have not been tested.")
h("Install it")
steps("Double-click <b>3MFusion_Windows_Installer_V0.6.1-beta_x64.exe</b>.",
      "The installer has no paid signature, so Windows may show \"Windows protected your PC\". If you got the file from someone you trust, press <b>More info</b>, then <b>Run anyway</b>.",
      "Choose whether to install it only for you, which needs no administrator rights, or for everyone on the PC.",
      "Accept the license, and choose the folder or leave the suggested one.",
      "Tick <b>Create a desktop shortcut</b> if you want one, then press <b>Install</b>.",
      "On the last page, leave <b>Start 3MFusion</b> ticked and press <b>Finish</b>.")
h("Start it")
dots("Open the Start menu, type <b>3MFusion</b> and press Enter, or double-click the desktop shortcut. The first start can take several seconds before the window appears.",
     "A saved project, a file ending in <b>.3mfusion</b>, opens with a double-click.",
     "Your 3MF, STL and OBJ files keep opening in the program you use now. Import them from inside 3MFusion.",
     "This guide is in the Start menu too, as <b>3MFusion guide</b>.")
h("Use it without installing")
p("Open the <b>3MFusion</b> app folder and double-click <b>3MFusion.exe</b>. Keep the whole folder together, because the program does not start without the <b>_internal</b> folder beside it. To use it on another PC, copy the whole folder.")
h("Update or remove it")
dots("To update, close 3MFusion and run the newer installer. It replaces the old version.",
     "To remove it, open Windows <b>Settings</b>, then <b>Apps</b>, find 3MFusion and press <b>Uninstall</b>. Your models and projects stay where you saved them.")
h("What happens to your files")
p("Everything runs on your computer. Nothing is uploaded. A file that you import is never changed: your work goes into a project or into the files you export.")

# ------------------------------------------------------------------ 2
chapter("The first five minutes")
p("Two short exercises with the samples that come with the app. They show the two main jobs: splitting a painted model, and putting parts together.")
pic("welcome", "The start page.", 80)
h("The start page")
table(("Button", "What it does"),
      ("Import a painted 3MF...", "Opens a 3MF, STL or OBJ file."),
      ("Import STL or OBJ parts to assemble...", "The same, but opens the Assemble workspace. Select all parts of the model in the file window at once."),
      ("Open project...", "Opens a .3mfusion project that you saved."),
      ("New empty project", "Shows the empty main window."),
      ("Hummingbird, Lantern, Airship", "Opens a sample. The first two are painted models to split. The airship is a set of parts."),
      ("Recent projects", "The last projects you saved. Click one to open it."))
p("You can also drop files anywhere in the window.")
page()
h("Exercise 1: split a painted model")
steps("Press <b>Lantern</b> on the start page.", "Press <b>Preview split</b> at the bottom of the right side. It may be below the edge, so scroll down.",
      "Pull the <b>Spread parts</b> slider under the picture. The cap, the spots, the underside, the stem and the base come apart.",
      "Press <b>Keep result</b>.", "Press <b>Export</b>, choose <b>3MF with separate objects...</b> and save the file. Open it in your slicer.")
pic("split-apart", "The lantern after step 3.", 84)
h("Exercise 2: put parts together")
steps("Press <b>New</b>, then <b>Import</b>, and choose the file you just exported.", "Press <b>Assemble</b> at the top.",
      "Press <b>Assemble automatically</b> and look at the preview.", "Press <b>Keep result</b>, then <b>Check the assembly</b>.")

# ------------------------------------------------------------------ 3
chapter("The window, the mouse and the keyboard")
pic("painted", "Left: parts and colors. Middle: the model. Right: the tools of the workspace. Bottom: progress and messages.", 60)
h("The bar at the top")
table(("Button", "Key", "What it does"),
      ("New", "Ctrl+N", "Closes the project and goes to the start page. Asks first if something is not saved."),
      ("Open", "Ctrl+O", "Opens a 3MFusion project. For models, use Import."),
      ("Save", "Ctrl+S", "Saves the project: all parts, colors, positions and reference pictures. The file is for 3MFusion only. For the slicer, use Export."),
      ("Import", "Ctrl+I", "Adds 3MF, STL or OBJ files to what is already open."),
      ("Export", "", "Saves files for the slicer, see chapter 11."),
      ("Undo, Redo", "Ctrl+Z, Ctrl+Y", "Takes back the last change, or repeats it."),
      ("Color Splitter, Assemble, Manual Cut, Connectors, Repair", "Ctrl+1 to Ctrl+5", "The five workspaces. They change the tools on the right. Your model stays the same."),
      ("Options", "Ctrl+6", "Settings for the mouse, the look, the speed and more, see chapter 12."))
h("The menus")
table(("Menu", "What is in it"),
      ("File", "New, Open, Recent projects, Save, Save As... (Ctrl+Shift+S, saves under a new name), Import, Export, Quit."),
      ("Edit", "Undo and Redo."),
      ("View", "Fit view (F) shows the whole model from the front. Switch between dark and light changes the look of the window."),
      ("Help", "How to place a part by hand opens a page with pictures on GitHub, in your browser. Third-party licences lists the software inside the app. About 3MFusion shows the version."))
page()
h("The mouse in the 3D picture")
p("This is how it works at first. You can choose other buttons, for example like in your slicer, in the <b>Options</b> tab.")
table(("Do this", "What happens"),
      ("Drag with the left button", "Turns the model"), ("Turn the wheel, or drag with the right button", "Zooms"),
      ("Drag with the middle button, or Shift and left drag", "Moves the picture sideways"), ("Ctrl and left drag", "Rolls the picture"),
      ("Click on the model", "Color Splitter: selects that color area. Other workspaces: selects the part"),
      ("Ctrl or Shift and click", "Adds to the selection, or takes one out of it"), ("Click beside the model", "Selects nothing"), ("Press F", "Shows the whole model again"))
h("Under the picture")
panel("under", 1, ("Show original", "Press it to see the model before the change, press it again to see the result."),
      ("Discard", "Throws the preview away. The model is as it was."),
      ("Keep result", "Accepts the preview. You can still undo it."),
      ("Spread parts", "Moves the parts apart on the screen, so that you can look between them. The real positions do not change."),
      ("Color borders", "Shows or hides the yellow lines around the painted areas."), below=True)
p("The first three only appear while there is a preview. While a preview is open, the other tools wait: keep or discard it first. On the right are the number of parts, triangles and colors, and the size.")
page()
h("At the bottom")
dots("The bar shows how far the work is, with an estimate of the time left. The estimate can be far off, above all while assembling.", "<b>Cancel</b> stops the work. Nothing is changed.",
     "The text field keeps every message, such as warnings and where a file was saved. Read it when something did not go as expected.")
h("If the app was closed without saving")
p("Unsaved work is stored every two minutes, or as often as you set it in the Options tab. After a crash or a power cut, the next start asks whether to open the stored project.")
pic("light", "The light look: View, Switch between dark and light.", 80)

# ------------------------------------------------------------------ 4
chapter("The lists of parts and colors")
panel("lists", 1,
      ("Parts.", "One line for each part. Click to select it, Ctrl and click for more than one. Double-click a name to change it. Untick a part to hide it. <b>Fit</b> says how an assembled part got its place, see chapter 7."),
      ("Colors and regions.", "One line for each color. A region is one connected patch of a color. The small arrow opens the list of regions. Click to select, untick to hide, double-click a name to change it."),
      ("All", "Selects every color."), ("Invert", "Selects the colors that were not selected, and the other way round."),
      ("Isolate", "Hides every color except the selected ones."), ("Show all", "Shows every color and every part again."),
      ("Merge selected", "Turns the selected colors into one. Select at least two. The first in the list stays."),
      ("Match similar", "Merges all colors that are nearly the same, for example two whites."),
      ("Tolerance.", "How different two colors may be for Match similar. 0 merges only equal colors. 20 is a good start. Higher values merge more."))
h("Right-click on a part")
table(("Choice", "What it does"), ("Show only these", "Hides all other parts. Show all brings them back."), ("Change color...", "Gives the whole part one color. Paint on it is removed."),
      ("Duplicate", "Makes a copy in the same place. Move it to see both."), ("Export as STL...", "Saves only the selected parts, one STL file each."), ("Delete", "Removes the parts from the project. Undo brings them back."))
tip("<b>Selected or not?</b> Most tools work on the selected parts. If nothing is selected, Splitter, Manual Cut and Repair work on all parts. Hidden parts are still in the project and are exported too. Delete what you do not want in the export.")

# ------------------------------------------------------------------ 5
chapter("Color Splitter: one solid part for each color")
p("This turns a model that was painted in Bambu Studio, OrcaSlicer or PrusaSlicer into separate solid parts. You print each in its own filament and put them together, without changing filament during the print.")
h("Step by step")
steps("Import the painted 3MF and choose <b>Color Splitter</b>.", "Look at the list of colors. If one color is there twice, select both and press <b>Merge selected</b>.",
      "Optional: smooth jagged borders with <b>Preview smoother borders</b>, then keep the result.", "Choose the <b>Method</b> and the <b>Clearance</b>.",
      "Press <b>Preview split</b>. Most models take half a minute to two minutes. A very detailed one, with a million triangles or more, can take five minutes or longer, because every painted detail is followed exactly. You can use other programs meanwhile.", "Pull <b>Spread parts</b> and turn the model to look at every part. Read the checks under the button.", "Press <b>Keep result</b> and export.")
h("What happens to small details")
p("The paint in your file is law. The split follows every painted border exactly, also strokes that are thinner than the cutting step, and the outside of the model keeps its shape. Nothing is merged or left out on its own.")
dots("If painted areas are narrower than the 0.4 mm line of a common nozzle, the app keeps them and tells you, because a slicer may leave them out when you print.",
     "You decide with <b>Smallest detail</b>: at 0 everything is kept. With 0.4, areas that are nowhere as wide as 0.4 mm take the color around them. The messages list what was changed.",
     "If an area cannot be split, the app names it and shows the place. It never drops one silently. Some models have razor-thin slivers with nothing behind them, smaller than 0.2 square millimeters. No solid can be made of those, so they take the color around them, and each one is listed with its place. Spots that lie buried in folds of the model, where nobody sees them, are only counted.")
h("Which method?")
table(("Method", "What you get", "Good for"),
      ("Through the body", "The parts fill the whole model and meet inside. They follow the paint, so some cannot be pushed together after printing.", "Large areas: a hat, a shirt, a stem"),
      ("Shallow inlay", "Each color becomes a thin piece in a pocket, as deep as Depth.", "Spots, letters, patterns, eyes"),
      ("Straight in one direction", "Pieces with straight walls that pull straight out. Areas that cannot be reached from that side are reported.", "Pieces you push in after printing, on one side of the model"))
page()
h("1. Clean up the borders")
panel("split", 1,
      ("Smoothing", "How strongly jagged borders are smoothed. Wiggles shorter than about twice this length disappear. 1 mm is a good start."),
      ("Push or pull", "Makes the selected color larger with a positive value, smaller with a negative one. Select a color first. The limit is 1.5 times the smoothing."),
      ("Preview smoother borders", "Smooths the selected colors, or all of them when none is selected. Only the paint changes, not the shape."),
      ("Paint brush", "Switch it on, select exactly one color on the left, and drag over the model to paint with it. Switch it off to turn the model again."),
      ("Brush size.", "The radius of the brush."))
h("Pick an area by its shape")
p("Smart fill is explained step by step in the next chapter.")
panel("split", 2,
      ("Smart fill", "Switch it on, then click on the model. The selection spreads until it meets a crease."),
      ("Angle", "How sharp a crease must be to stop the selection. A small angle picks a small area, a large one more. At the far right, everything connected is picked."),
      ("Ignore bumps under", "Fine texture smaller than this, such as knitting or fur, does not stop the selection. Auto suits the size of the part."),
      ("Stop at outer edges too", "For boxes and other shapes with sharp outer edges. Without it, only creases that go inwards count."),
      ("Cut it off as its own part", "Makes the picked area a solid part. It uses the method, depth, clearance and quality below."),
      ("Paint it", "Gives the picked area the color that is selected on the left. After that you can split by color."))
page()
h("2. Choose how to cut, 3. Preview and check")
panel("split", 3,
      ("Method", "See the table on the page before."),
      ("Depth", "How far the pieces reach into the model. Not used for Through the body. For eyes and spots, 2 mm is a good start."),
      ("Pull out towards", "The side to which the pieces come out. Only for Straight in one direction. <b>The current view</b> means towards you, as you see the model now."),
      ("Clearance", "The gap between the parts, in total. 0 is an exact fit for gluing or for printing in one go. 0.1 to 0.2 mm suits many printers for parts that you put together later."),
      ("Quality", "How finely the cut faces are made: 0.6, 0.35 or 0.2 mm. Standard is right for most models. The outside always keeps its exact shape."),
      ("Smallest detail", "0 keeps every painted detail, however small. That is the normal setting. See What happens to small details."),
      ("Make every region its own part", "Every patch becomes a part. 13 spots become 13 parts. Without it, all spots of one color are one part."),
      ("Split off only what is selected", "Splits off only the colors or regions you selected. The rest stays together."),
      ("Preview split", "Does the work and shows the result. Nothing changes until you press Keep result."))
page()
h("What the checks mean")
table(("Line", "Meaning"), ("closed solids", "Every part is watertight, so a slicer can print it."), ("Volume before and after", "The two should match. With a clearance, the removed volume is listed on its own line."),
      ("Missing, overlapping, extra", "Material that got lost, is there twice, or was added. Should be close to 0."), ("Outside surface moved", "How far the visible surface changed. Should be 0."),
      ("Color borders are within", "How exactly the cut follows the paint."),
      ("Triangle pairs cross each other", "Places where the surface runs through itself. Many downloaded models have thousands of them, and slicers usually cope. The app says how many the model had before the split, and how many are new. It does not delete them, because that could remove a part of the model."),
      ("Painted surface lies in no part", "Only shown when more paint got lost than tiny specks. The preview then counts as failed."))
p("If a check fails, the preview says so. Look at the messages, then try a finer quality, smoother borders or another method.")

# ------------------------------------------------------------------ 6
chapter("Smart fill: cut off one ball, nose or button")
p("Use this when a shape has the same color as what is around it, or no color at all. In this example, one green ball is cut off the green base.")
steps("In <b>Color Splitter</b>, press <b>Smart fill</b>.", "Click on the ball. The picked area lights up, and the messages say how large it is.")
pic("smartfill", "One click picked just this ball.", 53)
steps("Move <b>Angle</b> until the whole ball is picked and nothing else.", "Is something missing? Hold <b>Ctrl</b> and click on it. Is too much picked? Hold <b>Ctrl</b> and click there to take it away.",
      "Press <b>Cut it off as its own part</b>.", "Press <b>Keep result</b>. The ball is now a part of its own in the list. Right-click it to change its color or to export only this part.", start=3)
pic("smartfill-cut", "The ball as a part of its own.", 53)
h("If it does not pick what you want")
table(("Problem", "Try this"), ("Only a small patch is picked", "Raise Angle. On knitted or furry models, raise Ignore bumps under."), ("The whole model is picked", "Lower Angle."),
      ("It runs over the edge of a box", "Tick Stop at outer edges too."), ("There is no crease at all", "The app cannot know where the shape ends. Use the Paint brush instead, then split by color."))

# ------------------------------------------------------------------ 7
chapter("Assemble: put a model together from its parts")
p("Many downloads hold the parts lying next to each other on the plate. This workspace finds out how they belong together. The model does not have to be split with 3MFusion. The parts stay separate objects. Nothing is fused.")
h("Step by step")
steps("Import the 3MF, or all STL files of the model at once. Many files hold more than one version, see What the app reads in the file.",
      "Choose <b>Assemble</b> at the top. To see what the file holds before you start, press <b>Choose objects...</b>, explained below.", "Leave both boxes under <b>1. Put together</b> ticked.",
      "Select nothing, so that all parts are used, and press <b>Assemble automatically</b>. If the app finds objects that do not belong to the figure, it shows the list of objects first. A few parts take seconds. A detailed model with 20 to 40 parts takes one to six minutes on a fast PC. One with 75 parts took 15 minutes. With more parts, or on a slower PC, it takes longer: the app looks for the right place, not for the quickest one. A graphics card is used when it helps, but is not needed. You can use other programs meanwhile.",
      "Turn the preview and look at every part. Uncertain parts have an orange frame.", "Press <b>Keep result</b>.",
      "Work through the parts that are not certain, see the next pages.", "Press <b>Check the assembly</b> to look for overlaps and to get the building order.")
pic("loose", "Before: five loose parts.", 60)
pic("assembled", "After one press of Assemble automatically.", 60)
page()
h("What the app reads in the file")
p("A 3MF file says more than the shapes. The app reads all of it before it starts, and checks every hint against the shapes.")
table(("In the file", "How it is used"),
      ("Stored positions", "If the designer's program saved how the parts belong together, that place is tried first. It is used only when the surfaces really meet there."),
      ("Cuts made in the slicer", "When a part was cut in Bambu Studio or OrcaSlicer, the file notes which halves and which pins belong together. They go back exactly where the cut was."),
      ("The whole figure", "Some files hold the finished figure in one piece beside the loose parts. It stays out of the assembly, because you do not need it, and is marked <b>Not used</b>. Its shape helps to place the loose parts."),
      ("Two versions of a thing", "A chair in one piece and the same chair in halves, or a base with and without letters: one is used, the other is marked <b>Not used</b>. The same goes for a painted object for a printer with AMS or MMU beside the same thing in single-color parts."),
      ("A rough view of the figure", "In many files the slicer's assembly view shows the parts a few millimeters apart, like a drawing. When the parts already placed agree with that view, the app looks for the others close to where it has them."),
      ("Names and plates", "A name such as connector, dowel, optional or no AMS is a hint. The shape decides."))
page()
h("The list of objects: choose what belongs to your figure")
p("Before the search, the app sorts everything in the file. When something should be left out, it opens this list, so that you can decide. <b>Choose objects...</b> opens it at any time.")
pic("objects", "A file with the loose parts and the complete figure. The complete figure is not ticked.", 84)
table(("What it is", "Meaning", "At first"),
      ("Part", "Belongs to the figure, as far as the file tells.", "Used"), ("Connector", "A pin, a dowel or another loose connector.", "Used, as soon as a hole for it is found"),
      ("Another version", "The same thing once more, for example for a printer with AMS, or a second base.", "Not used"), ("Complete figure", "The whole figure in one object.", "Not used"),
      ("Optional", "The file calls it optional or an alternative.", "See the tick"), ("Printed note", "A note to the person who prints it, such as a sign with the filament colors.", "Not used"),
      ("Leftover", "A second copy that lies on no plate.", "Not used"))
steps("Click a line to see that object in the 3D picture. The last column says how the app knows what it is.", "Tick what you want to put together, and take the tick away from the rest. <b>As suggested</b> brings the app's own choice back. <b>All</b> and <b>None</b> tick everything or nothing.",
      "Press <b>Put the ticked ones together</b>.")
p("Nothing is deleted. What you leave out stays beside the model and is marked <b>Not used</b>. To build the other version, open the list again and swap the ticks. If a complete figure is all you need, you do not have to assemble anything: export it as it is.")
page()
h("When parts are left over")
p("3MFusion cannot always place every part. Some parts touch the model only a little, or fit in many spots equally well. Then this message appears:")
pic("left-over", "The message after an automatic assembly that left a part over.", 56)
dots("<b>Got it</b> closes the message. Then press <b>Keep result</b> and place the part with two clicks, see <b>Show the app where a part goes</b> in this chapter.",
     "<b>Open the directions (website)</b> opens the same steps with pictures on GitHub, in your browser. Nothing is opened before you press it. You find it again in the Help menu.",
     "<b>Do not show this again</b> switches the message off. The Options tab switches it on again.")
p("The message does not appear when only possible extras or other versions are left, such as spare dowels or a second chair.")
page()
h("How sure is the app? The Fit column")
p("After you keep the result, the <b>Fit</b> column in the list of parts shows how each part got its place, and how sure the app is. Rest the mouse on it to read the reason, the size of the touching surface and the neighbors.")
table(("Fit", "Meaning", "What to do"),
      ("Base", "The part to which the others were fitted.", "Nothing."), ("Saved 97 %", "The place came from the file and agrees with the shapes.", "A quick look."),
      ("Matched 99 %", "The surfaces fit each other.", "A quick look. A certain place can still be wrong, though rarely."), ("Connector 95 %", "Connector holes with the same number line up.", "A quick look."),
      ("Check! 60 %", "A best guess. It has an orange frame.", "If it is right, press Accept place. If not, press Next place or show the spot by clicking."),
      ("No place", "Nothing fitted well enough.", "Place it by hand. It may also be a spare part that does not belong in the figure."),
      ("Extra?", "A possible extra without a place: a dowel, a second copy, or another version of a part. Rest the mouse on it to read why.", "Look whether your figure needs it. Nothing is hidden or removed, and you can still place it by hand."),
      ("Not used", "Left out before the search: another version, the complete figure, a printed note, or something you unticked. Rest the mouse on it to read why.", "Nothing. Choose objects... changes it."), ("By hand", "You accepted the place.", "Nothing."))
h("Fix a part that is wrong")
steps("Click the part to select it.", "Press <b>Next place</b> to see the next place where it fits. Press it again for the one after that. This works when the search found more than one place.",
      "None of them is right? Use <b>Click where it goes...</b>, below.", "Is it nearly right? Press <b>Snap</b>.", "Still wrong? Move and turn it by hand, see the end of this chapter.", "Press <b>Accept place</b> if it is still marked Check!")
tip("If a model comes out in several groups, start with the groups. Select all parts of the small group with Ctrl and click, then use Click where it goes. The whole group moves together.")
page()
h("Show the app where a part goes")
steps("Press <b>Click where it goes...</b> The button then says <b>Click the part, where it will touch</b>.",
      "Click the part, on the side that will touch the model. It turns see-through, and the button says <b>Now click the spot where it goes</b>. If you selected the part before step 1, this step is skipped.",
      "Click the spot on the model. The app tries to fit the part there and shows a preview.", "Press <b>Keep result</b>, or <b>Discard</b> and click another spot.")
pic("aim-1", "Step 1. The stem lies beside its base. The other parts are hidden to make it easier.", 58)
pic("aim-2", "Step 2 is done: the stem was clicked at its lower end.", 58)
pic("aim-3", "Step 3: one click on the base, and the stem stands in its place.", 58)
page()
h("1. Put together: every button")
panel("assemble", 1,
      ("Add files...", "Imports more parts into the same project."),
      ("Use positions saved in the file", "3MF projects often remember how the parts belong together. Each saved place is checked against the shapes. Untick it if the file holds wrong positions."),
      ("Try every rotation when needed (slower)", "Finds parts that lie turned on the plate. Untick it only if all parts already stand the right way round."),
      ("Assemble automatically", "Places all parts, or only the selected ones when you selected two or more."),
      ("Choose objects...", "Lists everything the file holds and lets you tick what belongs to your figure, see The list of objects in this chapter."),
      ("Fit selected", "Searches the best place for the selected part on the visible parts. Hide parts it does not belong to."),
      ("Snap", "Settles a part that is already close onto the surface beside it."),
      ("Click where it goes...", "You show the spot, the app does the exact fit."),
      ("Fit connectors", "For models that were cut in a slicer with numbered connectors. Lines up the holes with the same number."),
      ("Next place", "Shows the next place where the selected part also fits."),
      ("Restore positions", "Puts the selected parts back where they were after the import."),
      ("Accept place", "Marks a part with Check! or No place as looked at by you."),
      ("Reference pictures...", "Shows or hides the picture panel. If there is no picture, it lets you choose one."))
p("Below these buttons, a note says which pictures the app has. If something is not settled, another button appears there, such as <b>Add a picture of the finished print...</b>, <b>Use the picture for all uncertain parts</b> or <b>Turn the model to the picture</b>. It does what it says.")
page()
h("Reference pictures")
p("Many 3MF files already bring pictures of the finished model. The app uses them on its own after the search, to choose when a part fits in several places. If there is none, add a photo. A picture is only a hint. It does not make the search faster, and it cannot place a part that fits nowhere.")
panel("picture", 1, ("&lt;", "The picture before."), ("&gt;", "The next picture."), ("Add...", "Loads one or more pictures. Best is a photo of the whole print in front of a plain background."),
      ("Remove", "Takes this picture out of the project. The file on your disk stays."), ("Fit", "Shows the whole picture after you zoomed in with the wheel."),
      ("Mark the model", "Press it and drag a box around the model in the picture. Do this when the background is busy."),
      ("Find this view", "Turns your model to the side that the picture shows, and says how well the outline and the colors agree. Useful to compare both by eye."),
      ("Choose by picture", "For an uncertain part with several possible places: takes the one that looks most like the picture. If no part is selected, it does this for all uncertain parts."))
page()
h("2. Check: every button")
panel("assemble", 2,
      ("Check the assembly", "Looks at all visible parts: overlaps, touching surfaces, how each part can be put in, and a building order. It changes nothing."),
      ("Show collisions", "Marks places where two parts overlap with red dots."), ("Show mating surfaces", "Marks surfaces that touch with green dots."),
      ("See through the other parts", "Makes everything see-through except the selected part."),
      ("Building order.", "The order in which to put the printed parts together. Click a step to see its way in as an arrow. <b>[push]</b> means that it needs a push or a snap. <b>[BLOCKED]</b>, in red, means that no straight way in was found."),
      ("Way in.", "Pull this slider to move the chosen part out and in, on the screen only."),
      ("Save report...", "Saves the check as a text file, with every part, its place and the reasons."))
pic("check", "The stem on its way in. The other parts are see-through.", 54)
table(("Line in the result", "Meaning"), ("Separate assemblies: 1", "All parts form one figure. With 2 or more, some groups are not connected."), ("Mating surfaces", "How many pairs of parts touch, and over what area."),
      ("Collisions", "Pairs of parts that take up the same space, with the shared volume. Under 1 mm³ is often harmless. More needs a look."), ("Ways in", "How many parts slide in freely, need a push, or are blocked."))
page()
h("3. Make room: when parts are too tight or blocked")
p("This removes a little hidden material, so that printed parts go together. Everything within 0.6 mm of a visible surface stays as it is. A change that would show on the outside is refused.")
panel("assemble", 3,
      ("Mode", "<b>No modification</b>: off. <b>Surface clearance</b>: a small gap along hidden touching faces. <b>Hidden interference relief</b>: opens a hidden way for a part that cannot be put in. <b>Manual clearance</b>: like surface clearance, with your own values."),
      ("Preset", "How wide the gap is, from 0.10 to 0.50 mm. 0.10 to 0.20 mm suits most printers. Choose Custom to type your own values."),
      ("Mating faces", "The gap between faces that meet head on. Only with Custom."), ("Connectors", "The gap along walls that slide past each other, such as pegs. Only with Custom."),
      ("Preview the change", "Shows the result. Nothing changes until you keep it."), ("Restore original component", "Gives the selected parts their full shape back, also later."))
steps("Press <b>Check the assembly</b>.", "Select the part that is too tight or blocked.", "Choose the mode and a preset, and press <b>Preview the change</b>.", "Read how much was removed, then press <b>Keep result</b>.", "Check the assembly again.")
page()
h("Move by hand, Line up, Change")
p("These buttons work on the parts you selected. Select them first.")
panel("assemble", 4,
      ("Move X", "How far to move to the right. A negative value moves to the left."), ("Move Y", "How far to move to the back."), ("Move Z", "How far to move up."),
      ("Move", "Moves the selected parts by these distances. Press it again to repeat."),
      ("Turn about X", "The angle for tipping forward or back."), ("Turn about Y", "The angle for tipping to the side."), ("Turn about Z", "The angle for turning on the plate."),
      ("Turn", "Turns the selected parts together about their shared center, first X, then Y, then Z."),
      ("Centre X", "Lines up the selected parts, left to right, with the center of the first one in the list."), ("Centre Y", "The same, front to back."), ("Centre Z", "The same, up and down."),
      ("Drop to plate", "Puts the lowest point of the selection on the plate, at height 0."),
      ("Scale", "Makes the selected parts larger or smaller by the value beside it. Scaled parts may no longer fit the others."), ("Scale value.", "100 % is the size now. 200 % is double."),
      ("Color...", "Gives the selected parts one color. Paint on them is removed."), ("Duplicate", "Copies the selected parts in the same place."), ("Delete", "Removes the selected parts. Undo brings them back."),
      ("Fuse into one solid...", "Joins the selected parts for good into one solid in one color. To print several colors, do not fuse. Use the combined 3MF export instead."))
tip("The small arrows in the corner of the picture show the directions: X, Y and Z.")

# ------------------------------------------------------------------ 8
chapter("Manual Cut: cut a part with a flat plane")
p("Use this when a part is too large for your printer, or prints better in two halves. Both sides get closed faces.")
steps("Choose <b>Manual Cut</b>. Select the part to cut. If nothing is selected, all parts are cut.", "Choose the direction with <b>Plane across</b>. The green plane shows where the cut will be.",
      "Move the slider until the plane is in the right place, or type a <b>Position</b>.", "Press <b>Preview cut</b>, look at the result with <b>Spread parts</b>, and press <b>Keep result</b>.")
panel("cut", 1,
      ("Plane across", "<b>X</b> cuts into left and right, <b>Y</b> into front and back, <b>Z</b> into top and bottom."), ("Tilt", "Leans the plane, from -89 to 89 degrees. 0 is straight."),
      ("Position", "The exact place of the cut in mm."), ("Slider.", "The same, by dragging from one end of the part to the other."),
      ("Keep", "<b>Both sides</b> gives two parts. <b>Upper side</b> or <b>Lower side</b> throws the other half away. Upper is the side with the larger number: right, back or top."),
      ("Preview cut", "Shows the result. Nothing changes until you keep it."))
pic("cut", "The plane through the envelope of the airship.", 62)
pic("cut-preview", "The two halves, spread apart.", 62)

# ------------------------------------------------------------------ 9
chapter("Connectors: pins that line up two parts")
p("Pins on one part and matching sockets in the other keep two halves in line while you glue them.")
steps("Put the two parts where they belong. They must touch, for example the two halves of a cut.", "Choose <b>Connectors</b> and select exactly these two parts, with Ctrl and click.",
      "Set the number, width and length of the pins.", "Press <b>Preview pins</b>. The app finds spots where both parts are thick enough.", "Pull <b>Spread parts</b> to look at them, then press <b>Keep result</b>.")
panel("connectors", 1,
      ("Shape", "<b>Round</b> pins are easy to print. <b>Square</b> ones also keep a single pin from turning."), ("Pins", "How many, from 1 to 12. Two are enough to stop the parts from turning."),
      ("Width", "How thick a pin is, in mm. Thin parts need thin pins."), ("Length", "How far a pin reaches into the other part."),
      ("Clearance", "How much wider the socket is than the pin. Use the fit test to find your value."), ("Wall", "How much material must stay around a socket."),
      ("Put the pins on the other part", "Swaps pins and sockets. Otherwise the pins go on the part that is higher in the list."), ("Preview pins", "Shows the result. Nothing changes until you keep it."),
      ("Export fit test...", "Saves a small strip with six sockets and one pin."))
pic("pins", "The two halves of the envelope with two pins and sockets.", 70)
h("Find the right clearance with the fit test")
steps("Set the <b>Width</b>, <b>Length</b> and <b>Shape</b> you want to use, and press <b>Export fit test...</b>", "Print the strip and the pin with the filament and settings of your model.",
      "Try the pin in the sockets. The notches at the edge count them.", "Use the clearance of the socket that holds the pin well without force.")
table(("Notches", "1", "2", "3", "4", "5", "6"), ("Clearance", "0.10 mm", "0.15 mm", "0.20 mm", "0.25 mm", "0.30 mm", "0.40 mm"))
p("The same value is a good start for <b>Clearance</b> in the Color Splitter and for <b>Make room</b> in Assemble.")
h("If no pins can be made")
table(("Message", "What to do"), ("have no mating faces", "The parts do not touch. Assemble them first."), ("no spot where both parts are thick enough", "Choose a smaller width, length or wall."),
      ("The mating face wraps around", "The parts could not be pushed together with pins. Leave them out."), ("The pins would collide", "Try other sizes, or tick Put the pins on the other part."))

# ------------------------------------------------------------------ 10
chapter("Repair: find and fix a broken model")
p("A slicer needs closed models. This workspace finds holes and other faults, and mends them. If a split, cut or export complains about a part, start here.")
steps("Choose <b>Repair</b>. Select a part, or nothing to look at all of them.", "Press <b>Inspect</b>. Faults appear in the list, and as red dots on the model.", "Click a fault in the list to look at it.",
      "Press <b>Preview repair</b>, and <b>Keep result</b> if it looks right.", "Press <b>Inspect</b> again.")
pic("repair", "A shell with a hole. The app found it and marked its border.", 52)
pic("repair-done", "The preview of the repair: the hole is closed.", 52)
table(("Word in the result", "Meaning"), ("Closed solid", "Ready to print."), ("Open edges", "There is a hole."), ("Non-manifold edges", "More than two faces meet at one edge."), ("Flipped edges", "A face looks inwards instead of outwards."),
      ("Degenerate or duplicate faces", "Faces without area, or two in one place."), ("Shells, tiny fragments", "How many separate pieces the part has, and crumbs among them."), ("Self-crossings", "The surface runs through itself."))
page()
h("Every button")
panel("repair", 1,
      ("Inspect", "Looks for faults and writes the result below the list. It changes nothing."), ("Faults.", "Click one to turn the view to it."),
      ("Save diagnostics...", "Saves every fault with its place to a text file."),
      ("Largest hole", "Larger holes are left open and reported, because closing them could be wrong, such as an open bottom."),
      ("Preview repair", "Joins loose edges, removes bad and double faces, turns faces the right way round and fills holes."),
      ("Allowed change", "For Simplify: how far the surface may move. 0.02 mm cannot be seen in a print."), ("Preview simplify", "Makes a heavy model lighter by using fewer triangles."),
      ("Step", "For Rebuild: the size of the smallest detail that is kept. Smaller is finer and slower."),
      ("Preview rebuild", "Makes a whole new surface. The last resort for models that cannot be mended. Details smaller than the step are lost."))

# ------------------------------------------------------------------ 11
chapter("Export and print")
pic("export", "The Export menu.", 34)
table(("Choice", "What you get", "Use it when"),
      ("Combined 3MF, parts kept together...", "One object made of all parts, in place, each with its filament number", "You print the whole model in one go with several filaments"),
      ("3MF with separate objects...", "One file, each part an object of its own, in the same positions", "You print the parts one by one, in one filament each"),
      ("One STL per part...", "A folder with one STL for each part. STL holds no color.", "Your slicer or a friend needs STL"),
      ("One 3MF per part...", "A folder with one 3MF for each part, with its color", "You want a file for each part"),
      ("ZIP of STL files...", "The same STL files in one ZIP", "You send them to someone"), ("ZIP of 3MF files...", "The same 3MF files in one ZIP", "You send them to someone"))
p("If a part is not a closed solid, the app warns you before it exports. Press No, and go to Repair.")
h("In the slicer")
steps("Open the exported 3MF as a project, or import it.", "For separate objects, use the slicer's own function to arrange them on the plate, and lay each part on a flat side.", "Check the filament of each part.",
      "Print settings are not in the file. Choose your printer, filament and quality in the slicer.")
p("The exports were read back and checked with the command line of Bambu Studio 2. The window of Bambu Studio was not tested with this version.")
h("Put the printed parts together")
steps("Print the fit test or one small part first, and see whether the clearance is right.", "Open your project, choose <b>Assemble</b> and press <b>Check the assembly</b>. Keep the <b>Building order</b> on the screen, or press <b>Save report...</b> and print the list.",
      "Remove supports and stringing from the faces that touch.", "Put the parts together in the listed order, without glue at first. For each step, the arrow and the slider show from which side the part goes in.",
      "Parts with <b>[push]</b> need some force. Parts marked <b>[BLOCKED]</b> may need to be tilted by hand. If that does not work, use <b>Make room</b> and print them again.", "If everything fits, take it apart and glue it in the same order.")

# ------------------------------------------------------------------ 12
chapter("Options")
p("The last tab at the top holds the settings. Every change works at once and is remembered for the next start. The app works well without changing anything here.")
panel("options", 1,
      ("Mouse buttons", "Which buttons turn, move and zoom the view. <b>3MFusion</b>: left turns, middle moves, right zooms. <b>Like Bambu and Orca</b>, the slicers Bambu Studio and OrcaSlicer: left turns, right moves. <b>Left moves, right turns</b>: the other way round. <b>Like Blender</b>: middle turns, Shift and middle moves, and the left button only selects. The line below the list says what each button does."),
      ("Keep the model upright while turning", "Ticked, the model turns like on a turntable and never tips over. Without it, it turns freely in every direction."),
      ("Turn the wheel the other way to zoom", "Swaps zooming in and out, if the wheel feels wrong to you."),
      ("Zoom towards the mouse pointer", "Ticked, the spot under the pointer stays in place while you zoom. Without it, the middle of the picture does."),
      ("Turning speed", "How far the model turns when you drag. 100 % is normal, 200 % is twice as far."),
      ("Zoom speed", "How much one step of the wheel zooms."),
      ("Colors", "The dark or the light look of the window. Your model keeps its own colors."))
page()
panel("options", 2,
      ("Processor threads", "How many threads of your processor the app may use. Fewer leave more power for other programs, but the work takes longer. The result stays the same."),
      ("Use the graphics card to assemble", "Part of the search runs on the graphics card. On three of four test models that saved 8 to 24 percent of the time, on the fourth it was a little slower. The certain places were the same with and without it. A guess can come out differently. Switch it off when the screen stutters while assembling, or when the graphics driver causes trouble. Without a suitable card the app uses the processor by itself."),
      ("Show a message when parts are left over", "The message after an automatic assembly that explains how to place the remaining parts."),
      ("Flash the taskbar when long work is done", "Only when the work took longer than 20 seconds and you are using another program."),
      ("Save a recovery copy", "How often unsaved work is stored, in case the computer stops. The copy stays on your computer. With Never, nothing can be recovered after a crash."),
      ("Reset all options", "Puts everything on this page back to how it was after the installation. Your projects are not touched."))

# ------------------------------------------------------------------ 13
chapter("Questions and problems")
table(("What you see", "What to do"),
      ("A part I need was not used", "Press Choose objects..., tick it, and put the ticked ones together again."),
      ("A part is called a guess because it cuts into its neighbor", "The file has it there, or it fits nowhere better, but it overlaps a little. Look at it from all sides. If it is right, press Accept place. Make room can remove the overlap inside."),
      ("Rings, lids or loose pieces get no place", "Parts that lie in each other with a lot of play leave no trace that the app could follow. Place them by hand."),
      ("I want to report a problem", "Press Save report... in Assemble, or copy the messages at the bottom. Open an issue on the GitHub page of 3MFusion and describe what you did, the version, your system, and what you expected. Attach a model only if you may share it."),
      ("Assembling takes very long", "The time grows with the number of parts and their detail, and the app takes the time it needs to be right. Delete parts you do not need, or select only the parts of one figure before you start. Cancel stops the search."),
      ("Splitting takes very long", "Models with a million triangles or more take minutes, because every painted detail is kept. Draft quality is faster and keeps the outside and the borders just as exact."),
      ("The model comes out in several groups", "Select all parts of one group and use Click where it goes. Groups that touch each other only a little often need this."),
      ("Two equal parts changed places", "They are the same shape, so it makes no difference for the print."),
      ("A left and a right part look alike", "When both fit each other's place as well, the app marks them Check! and does not decide. If they are the wrong way round, place each with Click where it goes."),
      ("A part called certain is wrong", "This happens, though rarely. Select it, then press Next place or use Click where it goes."),
      ("A part sits a little off", "Select it and press Snap."),
      ("I cannot press the tools", "A preview is open. Press Keep result or Discard."),
      ("I cannot turn the model", "The Paint brush is on: switch it off. Or Mouse buttons in the Options tab is set to Like Blender, where the left button only selects."),
      ("A click selects a color instead of a part", "That is how the Color Splitter works. Click the part in the list, or change to another workspace."),
      ("Parts are missing on the screen", "Press Show all under the list of colors."),
      ("Nothing was split", "The model needs at least two painted colors. If Split off only what is selected is ticked, select some of the colors, but not all."),
      ("The split says that the model is open", "Go to Repair, press Inspect, then Preview repair."),
      ("Printed parts cannot be pushed together", "Split again with Straight in one direction, or use Make room."),
      ("The colors of the file are missing", "STL files hold no colors. Colors from texture images are not read."),
      ("The scale is wrong", "STL files hold no units. The app takes them as millimeters. Use Scale: a model in inches needs 2540 %."),
      ("I want to start again", "Undo goes back step by step. Restore positions brings the parts back to where they were after the import. The file you imported is unchanged."), wide=True)
h("Words used in this guide")
table(("Word", "Meaning"), ("Part", "One solid piece in the list. It can have one or more colors."), ("Region", "One connected patch of a color."), ("Mating surface", "The faces where two parts touch."),
      ("Clearance", "A small gap, so that printed parts go together."), ("Solid", "A closed shape without holes, ready to print."), ("Preview", "A result that you have not accepted yet."), ("Triangles", "The small flat pieces a 3D model is made of. More means more detail."))

every = {(n, k + 1) for n, ps in controls.items() for k in range(len(ps))}
assert seen == every, every - seen
style = """@page{size:Letter;margin:15mm 16mm 17mm;@bottom-right{content:counter(page);font:9pt "Segoe UI";color:#5b6670}@bottom-left{content:"3MFusion 0.6.1";font:9pt "Segoe UI";color:#5b6670}}
body{font:10.3pt/1.42 "Segoe UI",Arial,sans-serif;color:#1d2329;margin:0}h1{font-size:34pt;margin:0;letter-spacing:-.5px}
h2{font-size:18pt;margin:0 0 6px;color:#0f7f70;break-after:avoid}h3{font-size:12.5pt;margin:13px 0 3px;break-after:avoid}section{break-before:page}.page{break-after:page}
img{display:block;border-radius:5px}figure{margin:8px 0;break-inside:avoid}figcaption{font-size:9pt;color:#5b6670;margin-top:2px}ol,ul{margin:4px 0 8px;padding-left:22px}li{margin:3px 0;break-inside:avoid}p{margin:4px 0 8px}b{color:#0d3f3a}
table{border-collapse:collapse;width:100%;margin:6px 0 10px}tr{break-inside:avoid}td,th{text-align:left;vertical-align:top;padding:3px 8px 3px 0;border-bottom:1px solid #d5dbe0}.wide td:first-child{width:62mm}td:first-child{font-weight:600;color:#0d3f3a;min-width:30mm}th{font-size:9pt;color:#5b6670}
.tip{background:#eaf6f4;border-left:4px solid #2fb5a4;padding:7px 11px;margin:9px 0;break-inside:avoid}.tag{color:#5b6670;font-size:14pt;margin:2px 0 14px}
.panel{display:flex;gap:16px;align-items:flex-start;margin:8px 0 10px;break-inside:avoid}.panel>img{width:41%;flex:none}.below{display:block}.below>img{width:86%}
.keys{list-style:none;counter-reset:k;padding:0;margin:0}.keys li{counter-increment:k;position:relative;padding-left:26px;margin:0 0 6px}.keys li:before{content:counter(k);position:absolute;left:0;top:1px;width:17px;height:17px;border-radius:9px;background:#e0503a;color:#fff;font:bold 8pt/17px "Segoe UI";text-align:center}.below .keys{margin-top:8px}
.toc td{font-weight:400;color:inherit}.toc td:last-child{text-align:right;width:14mm}"""
first = '<h1>3MFusion</h1><p class="tag">Split. Separate. Reassemble. The complete guide to version 0.6.1</p><p>3MFusion splits a painted multicolor model into solid parts, one for each color, and assembles models that come as separate parts, no matter where they are from: 3MF, STL or OBJ. This guide explains every button, menu and setting, and shows each function step by step.</p>'
shutil.copy(pics / "split-apart.png", out.parent / "guide" / "split-apart.png")
first += '<figure><img src="guide/split-apart.png" style="width:78%"></figure><table class="toc">' + "".join("<tr><td>%d. %s</td><td>%s</td></tr>" % (i, t, pages.get(t, "")) for i, t in enumerate(toc, 1)) + "</table>"
out.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>3MFusion 0.6.1: the complete guide</title><style>%s</style></head><body><section style="break-before:auto">%s%s</section></body></html>' % (style, first, "\n".join(body)), "utf-8")
(pics / "chapters.json").write_text(json.dumps(toc), "utf-8")
print("chapters", len(toc), "controls explained", sum(len(x) for ps in controls.values() for x in ps))
