"""The slow operations of the Assemble workspace. No widgets here."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..geometry import assemble as asm
from ..geometry import picture
from ..geometry.insertion import Paths, Plan, name_direction, plan
from ..geometry.relief import MIN_WALL, Workshop
from ..geometry.validate import check_part
from ..model import Part
from .operations import Outcome

LEVELS = ((0.9, "very sure"), (asm.SURE, "sure"), (0.55, "likely, please check"), (0.0, "uncertain"))


def level(confidence: float) -> str:
    return next(w for c, w in LEVELS if confidence >= c)


def _note(q: Part, name_of, basis=None) -> dict:
    """What a part remembers about how it got its place. Plain data, because projects save it."""
    return {"status": q.basis, "basis": basis or asm.WORDS[q.basis], "confidence": round(float(q.confidence), 3), "reason": q.reason,
            "neighbors": [name_of(k) for k in q.partners], "faces": list(q.faces), "evidence": list(dict.fromkeys(q.evidence)), "area": round(q.area, 2), "overlap": round(q.overlap, 3),
            "gap": round(q.gap, 3), "others": [[m.ravel().tolist(), round(float(c), 3)] for m, c in q.others], "group": int(q.group), "extra": q.extra, **({"version": True} if q.version else {})}


def auto_assemble(parts, rows, use_saved, every, budget, progress, cancelled, sorted_out=None, use=None) -> Outcome:
    """`sorted_out` and `use`: what the objects of the file are, and which of them somebody chose. See assemble()."""
    r = asm.assemble(parts, rows, use_saved, every, budget, progress, cancelled, sorted_out, use)
    motions = _spread(parts, rows, r)
    out = list(parts)
    for i in rows:
        q = parts[i].moved(motions[i]) if np.abs(motions[i] - np.eye(4)).max() > 1e-12 else replace(parts[i])
        q.report = parts[i].report
        q.metadata = {**parts[i].metadata, "placement": _note(r.placements[i], lambda k: parts[k].name)}
        out[i] = q
    every_row, rows = rows, [i for i in rows if not r.placements[i].version] or rows       # other versions are not missing parts
    b = [r.placements[i].basis for i in rows]
    placed = sum(x in (asm.SAVED, asm.CONNECTOR, asm.MATCHED, asm.KEPT) for x in b)
    main = max({r.placements[i].group for i in rows}, key=lambda g: sum(r.placements[i].group == g for i in rows))
    n = sum(r.placements[i].group == main for i in rows)
    extra = [i for i in rows if r.placements[i].extra]
    notes = ["%d of %d parts have a certain place, %d are a best guess, %d have no place yet." % (
        placed, len(rows), b.count(asm.UNCERTAIN), b.count(asm.UNPLACED) - len(extra))]
    if extra:
        notes.append("%d %s. Nothing was removed." % (len(extra), "part is a possible extra" if len(extra) == 1 else "parts are possible extras"))
    if n < len(rows):
        notes.append("The largest assembly holds %d parts. The others stand beside it." % n)
    if len(rows) < len(every_row):
        k = len(every_row) - len(rows)
        notes.append("%d %s not used, because %s not belong to the same figure. Nothing was removed." % ((k, "object was", "it does") if k == 1 else (k, "objects were", "they do")))
    for i in rows:
        q = r.placements[i]
        if q.extra:
            notes.append("%s: possible extra, because %s." % (parts[i].name, q.extra))
        elif q.basis in (asm.UNCERTAIN, asm.UNPLACED):
            notes.append("%s: %s, because %s." % (parts[i].name, asm.WORDS[q.basis].lower(), q.reason or "nothing better was found"))
    o = Outcome(out, "Automatic assembly", notes=notes + r.notes, details={"use_saved": use_saved, "every_rotation": every, "journal": r.journal})
    o.focus = [i for i in rows if r.placements[i].basis in (asm.UNCERTAIN, asm.UNPLACED)]
    return o


def assemble_with_pictures(parts, rows, use_saved, every, budget, palette, items, progress, cancelled, sorted_out=None, use=None) -> Outcome:
    """Automatic assembly. Then the pictures decide, as far as they can, between the places that fit an uncertain part."""
    share = 0.92 if items else 1.0
    o = auto_assemble(parts, rows, use_saved, every, budget, lambda f, m="": progress(share * f, m), cancelled, sorted_out, use)
    left = open_ends([o.parts[i] for i in rows])
    if not items or not left or not left["choice"]:
        return o
    c = choose_by_pictures(o.parts, [i for i in o.focus if (o.parts[i].metadata["placement"]["status"] == asm.UNCERTAIN)], palette, items,
                           lambda f, m="": progress(share + (1 - share) * f, m), cancelled)
    o.parts, o.notes = c.parts, o.notes + c.notes
    o.details.update(c.details)
    return o


def _spread(parts, rows, r) -> dict:
    """Separate assemblies must not stand in each other: put them side by side."""
    groups: dict = {}
    for i in rows:
        groups.setdefault(r.placements[i].group, []).append(i)
    motions = {i: r.placements[i].matrix for i in rows}
    taken = [parts[i].bounds() for i in range(len(parts)) if i not in motions]
    for g in sorted(groups.values(), key=lambda g: (r.placements[g[0]].version, -sum(np.prod(np.ptp(parts[i].bounds(), 0)) for i in g))):
        b = np.array([asm._box(parts[i].bounds(), motions[i]) for i in g])
        lo, hi = b[:, 0].min(0), b[:, 1].max(0)
        if any((lo < t[1] + 1).all() and (hi > t[0] - 1).all() for t in taken):
            m = np.eye(4)
            m[0, 3] = max(t[1][0] for t in taken) + 10 - lo[0]
            for i in g:
                motions[i] = m @ motions[i]
            lo, hi = lo + m[:3, 3], hi + m[:3, 3]
        taken.append(np.array([lo, hi]))
    return motions


def fit(parts, chosen, rest, how, progress, cancelled) -> Outcome:
    """how: "match", "snap" or "connector"."""
    if how == "connector":
        f = asm.connector_fit(parts, chosen, rest)
        got = [(f, 0.95, "")] if f else []
        basis, status = asm.WORDS[asm.CONNECTOR], asm.CONNECTOR
    else:
        got = asm.fit_selected(parts, chosen, rest, snap=how == "snap", progress=progress, cancelled=cancelled)
        basis, status = asm.WORDS[asm.MATCHED] if how == "match" else "Surface registration completed", asm.MATCHED
    if not got:
        raise ValueError({"connector": "These parts have no connector holes with the same number.",
                          "snap": "No matching surface was found near this position. Move the part closer, or use Fit selected.",
                          "match": "No place was found where these parts fit."}[how])
    f, c, why = got[0]
    if c < asm.SURE:
        status, basis = asm.UNCERTAIN, asm.WORDS[asm.UNCERTAIN]
    q = asm.Placement(f.matrix, status, c, [], f.area, f.overlap, f.gap, why,
                      [(g.matrix @ np.linalg.inv(f.matrix), cc) for g, cc, _ in got[1:5]])
    out = list(parts)
    for i in chosen:
        out[i] = parts[i].moved(f.matrix)
        out[i].metadata = {**parts[i].metadata, "placement": _note(q, str, basis)}
    notes = ["Confidence %.0f %% (%s). %.0f mm² of surface mate with a mean gap of %.2f mm. Overlap about %.2f mm³." % (
        100 * c, level(c), f.area, f.gap, f.overlap)]
    if why:
        notes.append("Note: %s." % why)
    if len(got) > 1:
        notes.append("%d other places fit too. 'Next place' shows them." % (len(got) - 1))
    return Outcome(out, {"match": "Fit", "snap": "Snap", "connector": "Connector fit"}[how], notes=notes, details={"how": how})


def fit_at(parts, chosen, rest, point, normal, onto, grip, progress, cancelled) -> Outcome:
    """Fit parts at the spot somebody clicked on the part `onto`. grip: where they clicked on the part itself, or None."""
    got = asm.fit_at(parts, chosen, rest, point, normal, grip, progress, cancelled)
    f, c, why = got[0]
    sure = c >= 0.9             # the right places in the tests had more, and the user is looking anyway
    group = (parts[onto].metadata.get("placement") or {}).get("group", 0)
    q = asm.Placement(f.matrix, asm.MATCHED if sure else asm.UNCERTAIN, c, [onto], f.area, f.overlap, f.gap, why,
                      [(g.matrix @ np.linalg.inv(f.matrix), cc) for g, cc, _ in got[1:]], group)
    out = list(parts)
    for i in chosen:
        out[i] = parts[i].moved(f.matrix)
        out[i].metadata = {**parts[i].metadata, "placement": _note(q, lambda k: parts[k].name, "Fitted where you clicked")}
    if f.area > 0:
        notes = ["Fitted at the spot you clicked. Confidence %.0f %% (%s)." % (100 * c, level(c)),
                 "%.0f mm² of surface mate with a mean gap of %.2f mm. Overlap about %.2f mm³." % (f.area, f.gap, f.overlap)]
    else:
        notes = ["Nothing there matches the shape of this part, so it was only laid on the spot. Move and turn it by hand, or click another spot."]
    if why and f.area > 0:
        notes.append("Note: %s." % why)
    if len(got) > 1:
        notes.append("%s there. Keep the result, then 'Next place' shows them." % (
            "1 other way to put it fits" if len(got) == 2 else "%d other ways to put it fit" % (len(got) - 1)))
    o = Outcome(out, "Fit at a spot", notes=notes, details={"how": "spot"})
    o.focus = list(chosen)
    return o


def next_place(parts, chosen):
    """Move on to the next remembered place. Returns new parts, or None."""
    p = parts[chosen[0]].metadata.get("placement") or {}
    others = p.get("others") or []
    if not others:
        return None
    (m, c), rest = others[0], others[1:]
    m = np.array(m).reshape(4, 4)
    back = np.linalg.inv(m)
    turn = [[(np.array(o).reshape(4, 4) @ back).ravel().tolist(), k] for o, k in rest] + [[back.ravel().tolist(), p["confidence"]]]
    out = list(parts)
    for i in chosen:
        out[i] = parts[i].moved(m)
        out[i].metadata = {**parts[i].metadata, "placement": {**p, "status": asm.UNCERTAIN, "basis": asm.WORDS[asm.UNCERTAIN], "confidence": c,
                                                              "others": turn, "reason": "chosen from several places that fit"}}
    return out


def open_ends(parts) -> dict | None:
    """What an automatic assembly left open, or None when nothing was assembled or everything is settled."""
    notes = [p.metadata.get("placement") or {} for p in parts]
    if not any(notes):
        return None
    out = {"guess": sum(n.get("status") == asm.UNCERTAIN for n in notes), "unplaced": sum(n.get("status") == asm.UNPLACED and not n.get("extra") for n in notes),
           "extra": sum(bool(n.get("extra")) and not n.get("version") and n.get("status") == asm.UNPLACED for n in notes),
           "version": sum(bool(n.get("version")) and n.get("status") == asm.UNPLACED for n in notes),
           "choice": sum(n.get("status") == asm.UNCERTAIN and bool(n.get("others")) for n in notes)}
    alone = {n.get("group") for n in notes if n and n.get("status") != asm.UNPLACED}
    out["separate"] = max(len(alone) - 1, 0)
    return out if out["guess"] or out["unplaced"] or out["extra"] or out["version"] or out["separate"] else None


def best_picture(parts, palette, items, progress, cancelled):
    """The picture that looks most like the largest assembly. Returns (index or None, outline agreement of each)."""
    by: dict = {}
    for p in parts:
        n = p.metadata.get("placement") or {}
        if p.visible and n.get("status") != asm.UNPLACED:
            by.setdefault(n.get("group"), []).append(p)
    some = max(by.values(), key=lambda g: sum(np.prod(np.ptp(p.bounds(), 0)) for p in g))
    scene, agree = None, []
    for k, i in enumerate(items):
        try:
            c = picture.Comparer(i["rgba"], i["box"])
        except ValueError:                      # the model does not stand out from the background
            agree.append(0.0)
            continue
        scene = scene or c.scene(some, palette)
        v = c.find(some, palette, lambda f, m="", k=k: progress((k + f) / len(items), "Looking at picture %d of %d" % (k + 1, len(items))),
                   cancelled, scene=scene)
        agree.append(v.outline)
    k = int(np.argmax(agree))
    return (k if agree[k] >= 0.75 else None), agree


def choose_by_pictures(parts, rows, palette, items, progress, cancelled) -> Outcome:
    """Like choose_by_picture, with the best one of several pictures. details["picture"] says which one."""
    k, agree = best_picture(parts, palette, items, lambda f, m="": progress(0.6 * f, m), cancelled)
    if k is None:
        o = Outcome(list(parts), "Choice by picture", notes=[
            "None of the %d pictures looks enough like the largest assembly (the best outline agrees to %.0f %%), so nothing was changed. "
            "Marking the model in a picture with a box can help." % (len(items), 100 * max(agree))])
        o.focus, o.details = [], {"pictures_tried": len(items)}
        return o
    o = choose_by_picture(parts, rows, palette, items[k]["rgba"], items[k]["box"], lambda f, m="": progress(0.6 + 0.4 * f, m), cancelled)
    o.notes.insert(0, "Picture %d of %d looks most like the assembly (outline %.0f %%)." % (k + 1, len(items), 100 * agree[k]))
    o.details.update(picture=k, pictures_tried=len(items))
    return o


def choose_by_picture(parts, rows, palette, rgba, box, progress, cancelled) -> Outcome:
    """Let a picture decide between the places that fit an uncertain part. rows: these parts, or None for all of them."""
    todo = [i for i, p in enumerate(parts) if (p.metadata.get("placement") or {}).get("others") and p.visible and
            (i in rows if rows else p.metadata["placement"]["status"] == asm.UNCERTAIN)]
    todo.sort(key=lambda i: -np.prod(np.ptp(parts[i].bounds(), 0)))
    cmp, now, views, notes, chosen = picture.Comparer(rgba, box), list(parts), {}, [], []
    for n, i in enumerate(todo):
        at = n / len(todo)
        group = parts[i].metadata["placement"].get("group")
        some = [k for k, p in enumerate(parts) if p.visible and (p.metadata.get("placement") or {}).get("group") == group]
        if group not in views:                  # separate assemblies stand beside each other, so each is looked at by itself
            views[group] = cmp.find([now[k] for k in some], palette, lambda f, m="": progress(at + f / len(todo), m), cancelled)
        v = views[group]
        name = parts[i].name
        if v.outline < 0.75:
            notes.append("%s: no side of its assembly looks like the picture (outline %.0f %%)." % (name, 100 * v.outline))
            continue
        progress(at, "Comparing the places of '%s'" % name)
        tries = [now]
        for _ in now[i].metadata["placement"]["others"]:
            tries.append(next_place(tries[-1], [i]))
        s = cmp.tell_apart([[t[k] for k in some] for t in tries], palette, v, some.index(i))
        if s is None:
            notes.append("%s: the picture does not show the difference between its places." % name)
            continue
        s, own = s
        k = int(np.argmax(s))
        order = sorted(s, reverse=True)
        told = "%s: agreement per place %s." % (name, ", ".join("%.0f %%" % (100 * x) for x in s))
        if order[0] - order[1] < 0.05 or order[0] < 0.5:
            notes.append(told + " The picture does not settle it, so nothing was changed.")
            continue
        if k and own[k] < 0.6:                  # a part that vanishes is no proof that it belongs there
            notes.append(told + " Place %d would hide it or does not show it as the picture does, so nothing was changed." % (k + 1))
            continue
        now = tries[k]
        q = now[i]
        now[i] = replace(q, metadata={**q.metadata, "placement": {**q.metadata["placement"], "basis": "Reference image assisted"}})
        now[i].report = q.report
        chosen.append(i)
        notes.append(told + (" It stays where it is." if k == 0 else " Place %d looks most like the picture." % (k + 1)))
    head = "The picture settled %d of %d parts that have several places." % (len(chosen), len(todo)) if todo else "No part has several places to choose from."
    o = Outcome(now, "Choice by picture", notes=[head, *notes])
    o.focus = chosen
    return o


# Checking -----------------------------------------------------------------
@dataclass
class Check:
    rows: list
    contacts: dict = field(default_factory=dict)        # (row, row) -> Fit
    plan: Plan | None = None
    plans: list = field(default_factory=list)           # one for every separate assembly
    collisions: list = field(default_factory=list)      # (row, row, mm3, points)
    mating: np.ndarray | None = None                    # points on mating surfaces
    groups: list = field(default_factory=list)          # separate assemblies
    names: list = field(default_factory=list)
    placements: list = field(default_factory=list)
    clearance: dict = field(default_factory=dict)       # row -> mm it must give way

    def text(self) -> str:
        n = lambda i: self.names[i]
        st = [p.get("status") for p in self.placements]
        more = sum(bool(p.get("extra")) and not p.get("version") and p.get("status") == asm.UNPLACED for p in self.placements)
        other = sum(bool(p.get("version")) and p.get("status") == asm.UNPLACED for p in self.placements)
        sure = sum(s in (asm.SAVED, asm.CONNECTOR, asm.MATCHED, asm.KEPT) for s in st)
        t = ["Parts: %d" % len(self.rows),
             "Placed with certainty: %d, best guess: %d, no place found: %d, possible extras: %d, not used: %d, placed by hand or as imported: %d" % (
                 sure, st.count(asm.UNCERTAIN), st.count(asm.UNPLACED) - more - other, more, other, sum(s is None or s == "manual" for s in st)),
             "Separate assemblies: %d" % len(self.groups),
             "Mating surfaces: %d pairs, %.0f mm²" % (sum(f.area > 1 for f in self.contacts.values()), sum(f.area for f in self.contacts.values())),
             "Collisions: %d" % len(self.collisions)]
        t += ["  %s and %s share %.2f mm³" % (n(i), n(j), v) for i, j, v, _ in self.collisions]
        for plan in self.plans:
            ok = [s for s in plan.steps if s.free]
            press = [s for s in plan.steps if not s.free and s.press]
            bad = [s for s in plan.steps if not s.free and not s.press]
            t += ["Ways in: %d free, %d need a push or a snap, %d blocked" % (len(ok), len(press), len(bad)), "Suggested order:",
                  "  1. Start with %s" % n(plan.base)]
            for k, s in enumerate(plan.steps, 2):
                t.append("  %d. %s, moving %s%s" % (k, " + ".join(n(i) for i in s.rows), name_direction(s.direction), self.why(s)))
        return "\n".join(t)

    def why(self, s) -> str:
        if s.free:
            return ""
        held = ", ".join("%s (%.0f mm²)" % (self.names[j], a) for j, a in sorted(s.blockers.items(), key=lambda x: -x[1]))
        if s.press:
            return ". Snaps or presses in: about %.2f mm must give way at %s" % (s.press, held)
        return ". BLOCKED by %s in every one of the %d directions tried" % (held, s.tried)


def check(parts, rows, progress, cancelled, paths: bool = True) -> Check:
    pieces = asm._Pieces(parts)
    eye = {i: np.eye(4) for i in rows}
    progress(0.05, "Measuring where the parts touch")
    c = Check(list(rows), names=[p.name for p in parts], placements=[parts[i].metadata.get("placement") or {} for i in rows])
    c.contacts = asm.contacts(parts, eye, pieces, cancelled, exact=True)
    pts = []
    for (i, j), f in c.contacts.items():
        a, b = pieces.shape(i), pieces.shape(j)
        d, n, _ = b.closest(a.p, 3)
        if f.area > 1:
            pts.append(a.p[(d < 0.35) & (np.einsum("ij,ij->i", n, a.n) < -0.8)])
        if f.overlap > max(0.5, 0.01 * f.area):
            deep = a.p[b.inside(a.p) & (d > 0.05)]
            e = b.p[a.inside(b.p)]
            c.collisions.append((i, j, float(f.overlap), np.concatenate([deep, e])))
    c.collisions.sort(key=lambda x: -x[2])
    c.mating = np.concatenate(pts) if pts else np.zeros((0, 3))
    # parts that touch belong together
    left, touch = set(rows), {i: set() for i in rows}
    for (i, j), f in c.contacts.items():
        if f.area > 1 or f.overlap > 0.5:
            touch[i].add(j)
            touch[j].add(i)
    while left:
        g, todo = set(), [left.pop()]
        while todo:
            i = todo.pop()
            g.add(i)
            todo += [k for k in touch[i] if k in left]
            left -= touch[i]
        c.groups.append(sorted(g))
    c.groups.sort(key=len, reverse=True)
    several = [g for g in c.groups if len(g) > 1] if paths else []
    done = 0.0
    for g in several:                           # each assembly has its own order, the largest comes first
        share = 0.7 * len(g) / sum(map(len, several))
        progress(0.3 + done, "Looking for ways in")
        p = Paths(parts, {i: np.eye(4) for i in g}, pieces=pieces, cancelled=cancelled)
        c.plans.append(plan(p, lambda f, m="": progress(0.3 + done + share * f, m)))
        done += share
    c.plan = c.plans[0] if c.plans else None
    progress(1, "Check finished")
    return c


# Making room ---------------------------------------------------------------
def make_room(parts, rows, mode, faces, walls, checked: Check | None, progress, cancelled) -> Outcome:
    """mode: "surface" or "relief". Works on the parts at `rows` within their assembly."""
    c = checked or check(parts, list(range(len(parts))), lambda f, m="": progress(0.4 * f, m), cancelled)
    group = next((g for g in c.groups if set(rows) & set(g)), None)
    if group is None or len(group) < 2:
        raise ValueError("Select a part that touches other parts.")
    shop = Workshop(parts, {i: np.eye(4) for i in group}, cancelled)
    records = []
    for n, i in enumerate(sorted(set(rows) & set(group))):
        step = c.plan.step_of(i) if c.plan else None
        progress(0.4 + 0.6 * n / len(rows), "Making room for %s" % parts[i].name)
        if mode == "surface":
            rest = [j for j in group if j != i]
            new, rec = shop.clearance(i, rest, faces, walls, None if step is None else step.direction)
        else:
            if step is None or step.free:
                records.append(_told(i, parts[i].name, "It can be inserted as it is, so nothing was changed."))
                continue
            order = [c.plan.base] + [k for s in c.plan.steps[:c.plan.steps.index(step)] for k in s.rows]
            new, rec = shop.relieve(step.rows, [j for j in order if j not in step.rows], -step.direction, faces)
        for j, q in new.items():
            r = next(x for x in rec if x.row == j)
            q.report = check_part(q.vertices, q.faces)
            old = shop.parts[j].metadata.get("changes", [])
            q.original = shop.parts[j].original or shop.parts[j]
            q.metadata = {**shop.parts[j].metadata, "changes": old + [
                {"mode": r.mode, "clearance": r.clearance, "volume_before": r.volume_before, "volume_after": r.volume_after, "removed": r.removed,
                 "location": list(r.location), "min_wall": r.min_wall, "outside_change": r.outside_change, "outside_same": r.outside_same,
                 "path_free": r.path_free}]}
            shop.parts[j] = q
        records += rec
    notes = [r.text() for r in records]
    notes += ["Warning: a wall of only %.2f mm remains in %s." % (r.min_wall, r.part) for r in records
              if r.accepted and r.min_wall is not None and r.min_wall < MIN_WALL]
    if not any(r.accepted for r in records):
        raise ValueError(" ".join(notes) or "Nothing needed to be changed.")
    o = Outcome(shop.parts, "Hidden trimming", notes=notes, details={"mode": mode, "faces": faces, "walls": walls})
    o.marks = np.concatenate([r.new_faces for r in records if r.accepted and r.new_faces is not None])
    o.records = records
    return o


def _told(row, name, text):
    from ..geometry.relief import Record
    return Record(row, name, "", reason=text)
