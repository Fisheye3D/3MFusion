"""The surface search on the graphics card, when there is one.

Judging millions of poses in a distance grid is the same small sum over and over, which a graphics card does for
thousands of poses at once. The steps are those of `contact`, so what comes out is refined and judged by the same code.
Without a suitable card, or when anything goes wrong on it, the processor does all of it. THREEMFUSION_GPU=0 switches it off."""
from __future__ import annotations

import os
import threading

import numpy as np

TURNS, RINGS, CHECKS = 24, 3, 64
ROOM = 1 << 20                  # poses one round can hand back

GRID = """
struct Grid { lo: vec3<f32>, h: f32, size: vec3<i32>, wide: f32, deep: vec3<i32>, tol: f32, count: vec4<u32>, reach: vec4<f32> };
@group(0) @binding(0) var<storage, read> index: array<i32>;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read> deep: array<u32>;
@group(0) @binding(3) var<uniform> g: Grid;

fn part(w: u32, k: u32) -> f32 { return f32(bitcast<i32>(w << (24u - 8u * k)) >> 24u); }

fn look(x: vec3<f32>) -> vec4<f32> {            // the normal, and the distance
    let a = (x - g.lo) / g.h;
    if (any(a < vec3<f32>(0.0))) { return vec4<f32>(0.0, 0.0, 0.0, 1e9); }
    let i = vec3<i32>(a);
    let p = i / 16;
    if (any(p >= g.size)) { return vec4<f32>(0.0, 0.0, 0.0, 1e9); }
    let o = index[(p.x * g.size.y + p.y) * g.size.z + p.z];
    if (o < 0) {
        let q = vec3<i32>((x - g.lo) / g.wide);
        if (all(q < g.deep)) {
            let k = u32((q.x * g.deep.y + q.y) * g.deep.z + q.z);
            if ((deep[k >> 5u] & (1u << (k & 31u))) != 0u) { return vec4<f32>(0.0, 0.0, 0.0, -1e9); }
        }
        return vec4<f32>(0.0, 0.0, 0.0, 1e9);
    }
    let e = i - p * 16;
    let w = cells[((o * 16 + e.x) * 16 + e.y) * 16 + e.z];
    let v = part(w, 0u);
    if (v >= 126.0) { return vec4<f32>(0.0, 0.0, 0.0, 1e9); }
    if (v == -100.0) { return vec4<f32>(0.0, 0.0, 0.0, -1e9); }
    let u = vec3<f32>(part(w, 1u), part(w, 2u), part(w, 3u)) * 0.01;
    return vec4<f32>(u, (v / 16.0 + dot(a - vec3<f32>(i) - 0.5, u)) * g.h);
}
"""

RING = GRID + """
@group(1) @binding(0) var<storage, read> spot: array<vec4<f32>>;         // for each point: itself, two directions beside it
@group(1) @binding(1) var<storage, read_write> ring: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= g.count.x) { return; }
    for (var k = 0u; k < 3u; k++) {
        for (var a = 0u; a < 24u; a++) {
            let t = 6.283185307179586 * f32(a) / 24.0;
            let x = spot[3u * i].xyz + g.reach[k] * (cos(t) * spot[3u * i + 1u].xyz + sin(t) * spot[3u * i + 2u].xyz);
            ring[72u * i + 24u * k + a] = clamp(look(x).w / g.h, -2.0, 2.0);
        }
    }
}
"""

# One reference point of the part: itself, its frame, its surroundings, 64 points near it with their normals.
SPOTS = """
struct Ref { x: vec4<f32>, frame: array<vec4<f32>, 3>, ring: array<vec4<f32>, 18>, q: array<vec4<f32>, 64>, n: array<vec4<f32>, 64> };
@group(1) @binding(0) var<storage, read> spot: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> ring: array<f32>;
@group(1) @binding(2) var<storage, read> refs: array<Ref>;
@group(1) @binding(3) var<storage, read_write> found: array<vec4<u32>>;
@group(1) @binding(4) var<storage, read_write> many: atomic<u32>;

fn judge(r: mat3x3<f32>, t: vec3<f32>, k: u32) -> f32 {
    var s = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let l = look(r * refs[k].q[i].xyz + t);
        if (l.w < -g.tol) { s -= 1.5; }
        else if (l.w < g.tol && dot(l.xyz, r * refs[k].n[i].xyz) < -0.7) { s += 1.0 - 0.5 * abs(l.w) / g.tol; }
        if ((i == 3u && s < 0.7) || (i == 7u && s < 2.0) || (i == 15u && s < 4.5) || (i == 31u && s < 9.0)) { return -1e9; }
    }
    return s / 64.0;
}

fn keep(i: u32, k: u32, turn: u32, s: f32) {
    let at = atomicAdd(&many, 1u);
    if (at < g.count.y) { found[at] = vec4<u32>(i, k, turn, bitcast<u32>(s)); }
}
"""

PAIRS = GRID + SPOTS + """
fn pose(i: u32, k: u32, turn: u32) -> f32 {
    let a = 6.283185307179586 * f32(turn) / 24.0;
    let b1 = cos(a) * spot[3u * i + 1u].xyz + sin(a) * spot[3u * i + 2u].xyz;
    let b2 = -sin(a) * spot[3u * i + 1u].xyz + cos(a) * spot[3u * i + 2u].xyz;
    let f = mat3x3<f32>(refs[k].frame[0].xyz, refs[k].frame[1].xyz, refs[k].frame[2].xyz);
    let r = mat3x3<f32>(vec3<f32>(spot[3u * i].w, spot[3u * i + 1u].w, spot[3u * i + 2u].w), b1, b2) * f;
    return judge(r, spot[3u * i].xyz - r * refs[k].x.xyz, k);
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let k = id.y;
    if (i >= g.count.x) { return; }
    var mine: array<f32, 72>;
    for (var j = 0u; j < 72u; j++) { mine[j] = ring[72u * i + j]; }
    var one = g.reach.w;
    var two = g.reach.w;
    var a = 99u;
    var b = 99u;
    for (var turn = 0u; turn < 24u; turn++) {
        var s = 0.0;
        for (var c = 0u; c < 3u; c++) {
            for (var j = 0u; j < 24u; j++) {
                let o = 24u * c + j;
                let v = refs[k].ring[o >> 2u][o & 3u];
                let e = mine[24u * c + (j + turn) % 24u] + v;
                s += select(select(0.0, select(0.35, 1.0, abs(v) < 1.9), abs(e) < 0.8), -1.2, e < -1.0);
            }
        }
        if (s > one) { two = one; b = a; one = s; a = turn; }
        else if (s > two) { two = s; b = turn; }
    }
    var best = -1e8;
    if (a < 24u) { best = max(pose(i, k, a), best); if (best > -1e8) { keep(i, k, a, best); } }
    if (b < 24u) { let s = pose(i, k, b); if (s > best) { keep(i, k, b, s); } }
}
"""

ALONG = GRID + SPOTS + """
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let k = id.y;
    if (i >= g.count.x || ring[i] + refs[k].x.w > 385.0) { return; }        // together they would fill more than there is room for
    let f = mat3x3<f32>(refs[k].frame[0].xyz, refs[k].frame[1].xyz, refs[k].frame[2].xyz);
    let r = mat3x3<f32>(vec3<f32>(spot[3u * i].w, spot[3u * i + 1u].w, spot[3u * i + 2u].w), spot[3u * i + 1u].xyz, spot[3u * i + 2u].xyz) * f;
    let s = judge(r, spot[3u * i].xyz - r * refs[k].x.xyz, k);
    if (s > -1e8) { keep(i, k, 0u, s); }
}
"""

MANY = """
struct Pose { r: array<vec4<f32>, 3> };          // rows, with the shift at their ends
@group(1) @binding(0) var<storage, read_write> poses: array<Pose>;
@group(1) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> n: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> score: array<f32>;
"""

JUDGE = GRID + MANY + """
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= g.count.x) { return; }
    let r = transpose(mat3x3<f32>(poses[k].r[0].xyz, poses[k].r[1].xyz, poses[k].r[2].xyz));
    let t = vec3<f32>(poses[k].r[0].w, poses[k].r[1].w, poses[k].r[2].w);
    var s = 0.0;
    var bad = 0.0;
    var d = vec3<f32>(0.0);
    var o = vec3<f32>(0.0);
    for (var i = 0u; i < g.count.y; i++) {
        let l = look(r * q[i].xyz + t);
        if (l.w < -g.tol) { bad += 1.5; }
        else if (l.w < g.tol && dot(l.xyz, r * n[i].xyz) < -0.7) {
            let w = 1.0 - 0.5 * abs(l.w) / g.tol;
            s += w;
            d += w * l.xyz * l.xyz;
            o += w * l.xxy * l.yzz;
        }
    }
    if (s <= bad) { score[k] = 0.0; return; }
    d /= s;
    o /= s;
    let mean = (d.x + d.y + d.z) / 3.0;
    let c = d - mean;
    let e = sqrt(max((dot(c, c) + 2.0 * dot(o, o)) / 6.0, 1e-12));
    let det = c.x * (c.y * c.z - o.z * o.z) - o.x * (o.x * c.z - o.z * o.y) + o.y * (o.x * o.z - c.y * o.y);
    let turn = acos(clamp(det / (2.0 * e * e * e), -1.0, 1.0)) / 3.0;
    let least = mean + 2.0 * e * cos(turn + 2.0943951023931953);
    score[k] = (s * (0.5 + 0.5 * min(max(least, 0.0) / 0.03, 1.0)) - bad) / f32(g.count.y);
}
"""

SLIDE = GRID + MANY + """
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= g.count.x) { return; }
    var r = transpose(mat3x3<f32>(poses[k].r[0].xyz, poses[k].r[1].xyz, poses[k].r[2].xyz));
    var t = vec3<f32>(poses[k].r[0].w, poses[k].r[1].w, poses[k].r[2].w);
    let size = f32(g.count.y);
    for (var s = 0u; s < g.count.z; s++) {
        let far = max(g.reach.x * pow(0.82, f32(s)), g.h);
        let c = r * g.reach.yzw + t;                            // the middle of the points
        var a = array<f32, 36>();                               // cleared by hand: a bare `var` keeps the last step's numbers
        var b = array<f32, 6>();
        var hits = 0u;
        for (var i = 0u; i < g.count.y; i++) {
            let y = r * q[i].xyz + t;
            let l = look(y);
            if (abs(l.w) >= far || dot(l.xyz, r * n[i].xyz) > -0.6) { continue; }
            hits++;
            let f = l.w / far;
            let w = (1.0 - f * f) * (1.0 - f * f);
            let x = cross(y - c, l.xyz);
            let j = array<f32, 6>(x.x, x.y, x.z, l.x, l.y, l.z);
            for (var m = 0u; m < 6u; m++) {
                b[m] -= w * j[m] * l.w;
                for (var o = 0u; o <= m; o++) { a[6u * m + o] += w * j[m] * j[o]; }
            }
        }
        if (hits < 10u) { break; }
        var all = 0.0;
        for (var m = 0u; m < 6u; m++) { all += a[7u * m]; }
        for (var m = 0u; m < 6u; m++) { a[7u * m] += 1e-4 * all / 6.0 + 1e-12; }
        for (var m = 0u; m < 6u; m++) {
            for (var o = 0u; o <= m; o++) {
                var v = a[6u * m + o];
                for (var e = 0u; e < o; e++) { v -= a[6u * m + e] * a[6u * o + e]; }
                if (m == o) { a[7u * m] = sqrt(max(v, 1e-12)); } else { a[6u * m + o] = v / a[7u * o]; }
            }
        }
        for (var m = 0u; m < 6u; m++) {
            for (var e = 0u; e < m; e++) { b[m] -= a[6u * m + e] * b[e]; }
            b[m] /= a[7u * m];
        }
        for (var z = 0u; z < 6u; z++) {
            let m = 5u - z;
            for (var e = m + 1u; e < 6u; e++) { b[m] -= a[6u * e + m] * b[e]; }
            b[m] /= a[7u * m];
        }
        var v = vec3<f32>(b[0], b[1], b[2]);
        var w = length(v);
        if (w > 1e-9) { v /= w; } else { v = vec3<f32>(1.0, 0.0, 0.0); w = 0.0; }
        w = min(w, 0.2);
        let sn = sin(w);
        let cs = cos(w);
        for (var m = 0u; m < 3u; m++) { r[m] = r[m] * cs + cross(v, r[m]) * sn + v * dot(v, r[m]) * (1.0 - cs); }
        r[0] = normalize(r[0]);
        r[1] = normalize(r[1] - r[0] * dot(r[0], r[1]));
        r[2] = cross(r[0], r[1]);
        let e = t - c;
        t = e * cs + cross(v, e) * sn + v * dot(v, e) * (1.0 - cs) + c + vec3<f32>(b[3], b[4], b[5]);
    }
    let out = transpose(r);
    for (var m = 0u; m < 3u; m++) { poses[k].r[m] = vec4<f32>(out[m], t[m]); }
}
"""


def _vec4(a, w=0.0):
    """Rows of three numbers, made rows of four: that is how the card wants them."""
    a = np.asarray(a)
    out = np.empty((*a.shape[:-1], 4), np.float32)
    out[..., :3], out[..., 3] = a, w
    return out


class Card:
    def __init__(self):
        import wgpu
        self.wgpu, self.lock = wgpu, threading.RLock()
        a = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if a is None or a.info["adapter_type"] not in ("DiscreteGPU", "IntegratedGPU"):
            raise RuntimeError("no graphics card")
        self.name, self.kind = a.info["device"], a.info["adapter_type"]
        most = {k: min(int(a.limits[k]), 1 << 30) for k in ("max-storage-buffer-binding-size", "max-buffer-size")}
        self.most = min(most.values())
        self.device = a.request_device_sync(required_limits=most)
        self.pipes: dict = {}

    def pipe(self, code):
        if code not in self.pipes:
            self.pipes[code] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": self.device.create_shader_module(code=code), "entry_point": "main"})
        return self.pipes[code]

    def buffer(self, data, read=False):
        u = self.wgpu.BufferUsage
        kind = u.STORAGE | u.COPY_DST | (u.COPY_SRC if read else 0)
        if isinstance(data, int):
            return self.device.create_buffer(size=data, usage=kind)
        data = np.ascontiguousarray(data)
        if data.nbytes > self.most:
            raise MemoryError("too large for the graphics card")
        return self.device.create_buffer_with_data(data=data if data.nbytes else np.zeros(4, np.float32), usage=kind)

    def run(self, code, grid, params, buffers, groups):
        p = self.pipe(code)
        uniform = self.device.create_buffer_with_data(data=params, usage=self.wgpu.BufferUsage.UNIFORM)
        bind = lambda k, b: self.device.create_bind_group(layout=p.get_bind_group_layout(k), entries=[{"binding": n, "resource": {"buffer": x}} for n, x in enumerate(b)])
        c = self.device.create_command_encoder()
        s = c.begin_compute_pass()
        s.set_pipeline(p)
        s.set_bind_group(0, bind(0, [*grid, uniform]))
        s.set_bind_group(1, bind(1, buffers))
        s.dispatch_workgroups(*groups)
        s.end()
        self.device.queue.submit([c.finish()])

    def read(self, buffer, kind, size=None):
        return np.frombuffer(self.device.queue.read_buffer(buffer, size=size), kind)


_card: list = []
_making = threading.Lock()
_allowed = [True]


def card() -> Card | None:
    """The graphics card, looked for once and only when it is needed."""
    if not _card:
        with _making:
            if not _card:
                try:
                    _card.append(Card() if _allowed[0] and os.environ.get("THREEMFUSION_GPU", "1") != "0" else None)
                except Exception:
                    _card.append(None)
    return _card[0]


def allow(on: bool):
    """Whether the card may be used. It is looked for anew when it is needed next."""
    if on != _allowed[0]:
        _allowed[0] = on
        _card.clear()


def give_up():
    """Something went wrong on the card: the processor does the rest."""
    _card[:] = [None]


class Grid:
    """A distance field on the card."""

    def __init__(self, field):
        self.card, self.field = card(), field
        d = np.empty((*field.d.shape, 4), np.int8)
        d[..., 0], d[..., 1:] = field.d, field.n
        deep = np.packbits(field.deep.ravel(), bitorder="little")
        deep = np.concatenate([deep, np.zeros(-len(deep) % 4 + 4, np.uint8)])
        self.buffers = [self.card.buffer(x) for x in (field.index, d, deep)]

    def params(self, count, tol, reach=(0, 0, 0, 0)):
        f = self.field
        p = np.zeros(20, np.float32)
        i = p.view(np.int32)
        p[:3], p[3], i[4:7], p[7], i[8:11], p[11] = f.lo, f.h, f.index.shape, f.wide, f.deep.shape, tol
        i[12:12 + len(count)] = count
        p[16:20] = reach
        return p

    def spots(self, points, frames, radii=None):
        """Points to lay others on, and what lies around each of them."""
        s = np.empty((len(points), 3, 4), np.float32)
        s[:, 0, :3], s[:, 1, :3], s[:, 2, :3], s[:, :, 3] = points, frames[:, :, 1], frames[:, :, 2], frames[:, :, 0]
        spot = self.card.buffer(s)
        if radii is None:
            return spot, None
        if 288 * len(points) > self.card.most:
            raise MemoryError("too large for the graphics card")
        ring = self.card.buffer(288 * len(points))
        self.card.run(RING, self.buffers, self.params((len(points),), 0, (*radii, 0)), [spot, ring], (len(points) // 64 + 1, 1, 1))
        return spot, ring

    def lay(self, code, points, frames, spot, ring, x, own, rings, corner, q, qn, tol, need, keep):
        """For each reference point of the part: its best `keep` poses on the points, as (scores, turns, shifts)."""
        r = np.zeros((len(x), 4 + 12 + 72 + 256 + 256), np.float32)
        r[:, :3], r[:, 3] = x, corner
        r[:, 4:16] = _vec4(own).reshape(len(x), 12)
        if rings is not None:
            r[:, 16:88] = rings.reshape(len(x), 72)
        r[:, 88:344], r[:, 344:] = _vec4(q).reshape(len(x), 256), _vec4(qn).reshape(len(x), 256)
        c = self.card
        with c.lock:
            found, many = c.buffer(16 * ROOM, True), c.buffer(np.zeros(1, np.uint32), True)
            c.run(code, self.buffers, self.params((len(points), ROOM), tol, (0, 0, 0, need)), [spot, ring, c.buffer(r), found, many], (len(points) // 64 + 1, len(x), 1))
            n = int(c.read(many, np.uint32)[0])
            if n > ROOM:
                raise MemoryError("more places than expected")
            got = c.read(found, np.uint32, 16 * n).reshape(-1, 4) if n else np.zeros((0, 4), np.uint32)
            found.destroy()
        s = got[:, 3].copy().view(np.float32).astype(float)
        o = np.lexsort((got[:, 2], got[:, 0], -s, got[:, 1]))
        got, s = got[o], s[o]
        start = np.searchsorted(got[:, 1], np.arange(len(x)))
        o = np.arange(len(got)) - start[got[:, 1]] < keep
        i, k, turn, s = got[o, 0], got[o, 1], got[o, 2] * (2 * np.pi / TURNS), s[o]
        b = frames[i].copy()
        ca, sa = np.cos(turn)[:, None], np.sin(turn)[:, None]
        b[:, :, 1], b[:, :, 2] = ca * frames[i, :, 1] + sa * frames[i, :, 2], -sa * frames[i, :, 1] + ca * frames[i, :, 2]
        rs = b @ np.swapaxes(own[k], 1, 2)
        return s, rs, points[i] - np.einsum("nij,nj->ni", rs, x[k])

    def poses(self, rs, ts, q, qn):
        return Poses(self, rs, ts, q, qn)


class Poses:
    """Many poses of one part that are judged and slid on the card."""

    def __init__(self, grid, rs, ts, q, qn):
        self.grid, self.q = grid, q
        p = np.empty((len(rs), 3, 4), np.float32)
        p[:, :, :3], p[:, :, 3] = rs, ts
        c = grid.card
        self.count, self.buffers = len(rs), [c.buffer(p, True), c.buffer(_vec4(q)), c.buffer(_vec4(qn)), c.buffer(4 * max(len(rs), 1), True)]

    def judge(self, count, tol):
        c = self.grid.card
        with c.lock:
            c.run(JUDGE, self.grid.buffers, self.grid.params((self.count, count), tol), self.buffers, (self.count // 64 + 1, 1, 1))
            return c.read(self.buffers[3], np.float32, 4 * self.count).astype(float)

    def slide(self, count, reach, steps):
        c = self.grid.card
        with c.lock:
            c.run(SLIDE, self.grid.buffers, self.grid.params((self.count, count, steps), 0, (reach, *self.q[:count].mean(0))), self.buffers[:3], (self.count // 16 + 1, 1, 1))
            p = c.read(self.buffers[0], np.float32).reshape(-1, 3, 4).astype(float)
        return p[:, :, :3].copy(), p[:, :, 3].copy()
