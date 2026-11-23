import Poco from "commodetto/Poco";
import Message from "pebble/message";
import Accelerometer from "embedded:sensor/Accelerometer";

// --- core (shared with the node tests) ---
// Any complete face as in web/custom.html: cells [w, x, y, a, b] on a W x H grid, the subsets
// summing to s, and one mixed-radix digit of k = (cycle * P + N) per shown sum. XS on Pebble
// strips BigInt ("dead strip"), so big integers are base-1e7 limbs.

// Default face in the order of hraj.si's bitmasks (bit i = cell i); colours index PALETTE
const LEGACY = {
	W: 6, H: 10,
	cells: [[1, 3, 5, 1, 1], [2, 3, 6, 1, 2], [4, 4, 6, 2, 2], [6, 3, 8, 3, 2], [12, 4, 0, 2, 6], [15, 0, 5, 3, 5], [20, 0, 0, 4, 5]],
	colors: [3, 0, 3, 2, 2, 1, 0]
};
// ordering from hraj.si/now as bitmasks; ORDERING[s] lists combos summing to s
const ORDERING = [
	[127,0],[1],[2],[3],[4],[5],[8,6],[9,7],[10],[11],
	[12],[13],[16,14],[17,15],[18],[32,19],[33,20],[34,21],[35,24,22],[36,25,23],
	[64,37,26],[65,40,38,27],[66,41,39,28],[67,42,29],[68,43,30],[69,44,31],[72,70,45],[73,71,48,46],[49,74,47],[75,50],
	[51,76],[77,52],[80,53,78],[81,79,56,54],[82,57,55],[96,83,58],[97,84,59],[98,85,60],[99,88,86,61],[100,89,87,62],
	[101,90,63],[104,102,91],[105,103,92],[106,93],[107,94],[108,95],[109],[112,110],[113,111],[114],
	[115],[116],[117],[120,118],[121,119],[122],[123],[124],[125],[126]
];

// --- signed big integers { s: 1 | -1, d: base-1e7 limbs, least significant first } ---
const BASE = 10000000;
const trim = d => { while (d.length && !d[d.length - 1]) d.pop(); return d; };
const norm = (s, d) => ({ s: trim(d).length ? s : 1, d });
function big(x) { // integer, |x| < 2^53
	const d = [];
	for (let v = Math.abs(x); v > 0; v = Math.floor(v / BASE)) d.push(v % BASE);
	return norm(x < 0 ? -1 : 1, d);
}
function bigStr(str) { // decimal, optional sign
	const digits = str.replace(/^[+-]/, ""), d = [];
	for (let e = digits.length; e > 0; e -= 7) d.push(Number(digits.slice(Math.max(0, e - 7), e)));
	return norm(str[0] === "-" ? -1 : 1, d);
}
function str(x) {
	if (!x.d.length) return "0";
	let r = String(x.d[x.d.length - 1]);
	for (let i = x.d.length - 2; i >= 0; i--) r += String(x.d[i]).padStart(7, "0");
	return (x.s < 0 ? "-" : "") + r;
}
function cmpMag(a, b) {
	if (a.length !== b.length) return a.length - b.length;
	for (let i = a.length - 1; i >= 0; i--) if (a[i] !== b[i]) return a[i] - b[i];
	return 0;
}
function addMag(a, b) {
	const r = [];
	let c = 0;
	for (let i = 0; i < Math.max(a.length, b.length) || c; i++) {
		const t = (a[i] || 0) + (b[i] || 0) + c;
		r.push(t % BASE);
		c = t >= BASE ? 1 : 0;
	}
	return r;
}
function subMag(a, b) { // |a| >= |b|
	const r = [];
	let c = 0;
	for (let i = 0; i < a.length; i++) {
		let t = a[i] - (b[i] || 0) - c;
		c = t < 0 ? 1 : 0;
		r.push(t + c * BASE);
	}
	return r;
}
function add(x, y) {
	if (x.s === y.s) return norm(x.s, addMag(x.d, y.d));
	return cmpMag(x.d, y.d) >= 0 ? norm(x.s, subMag(x.d, y.d)) : norm(y.s, subMag(y.d, x.d));
}
function mul(x, y) {
	const r = new Array(x.d.length + y.d.length).fill(0);
	for (let i = 0; i < x.d.length; i++) {
		let c = 0;
		for (let j = 0; j < y.d.length || c; j++) {
			const t = r[i + j] + x.d[i] * (y.d[j] || 0) + c;
			r[i + j] = t % BASE;
			c = Math.floor(t / BASE);
		}
	}
	return norm(x.s * y.s, r);
}
// floor division by 1 <= m < 9e8: x = q * m + r, 0 <= r < m
function divmod(x, m) {
	const q = new Array(x.d.length);
	let r = 0;
	for (let i = x.d.length - 1; i >= 0; i--) {
		const t = r * BASE + x.d[i];
		q[i] = Math.floor(t / m);
		r = t % m;
	}
	if (x.s > 0 || !r) return { q: norm(x.s, q), r };
	return { q: norm(-1, addMag(trim(q), [1])), r: m - r };
}

// --- faces ---
// The tables are typed arrays: the XS heap has room for about 1500 slots.
// Ordering: masks (bit i = cell i) of the subsets summing to s mod S are
// masks[off[s] .. off[s + 1]), full face first at 0. Enumeration bit j is the
// j-th smallest weight, as in custom.html.
function buildOrdering(face) {
	const S = face.W * face.H, ws = face.cells.map(c => c[0]), n = ws.length;
	const off = new Uint16Array(S + 1);
	let masks;
	if (ws.slice().sort((a, b) => a - b).join() === "1,2,4,6,12,15,20") {
		const idx = LEGACY.cells.map(c => ws.indexOf(c[0]));
		masks = new Uint16Array(128);
		let k = 0;
		ORDERING.forEach((opts, sum) => {
			off[sum] = k;
			for (const m of opts) {
				let r = 0;
				for (let i = 0; i < 7; i++) if (m >> i & 1) r |= 1 << idx[i];
				masks[k++] = r;
			}
		});
		off[S] = k;
		return { off, masks, legacy: true };
	}
	const order = ws.map((w, i) => i).sort((i, j) => (ws[i] - ws[j]) || (i - j));
	const total = 1 << n, sums = new Uint16Array(total), cellMask = new Uint16Array(total);
	for (let m = 0; m < total - 1; m++) {
		let sum = 0, mask = 0;
		for (let j = 0; j < n; j++) if (m >> j & 1) { sum += ws[order[j]]; mask |= 1 << order[j]; }
		sums[m] = sum;
		cellMask[m] = mask;
	}
	const count = new Uint16Array(S);
	count[0] = 1; // the full face
	for (let m = 0; m < total - 1; m++) count[sums[m]]++;
	for (let sum = 0; sum < S; sum++) {
		if (!count[sum]) throw new Error("weights are not complete");
		off[sum + 1] = off[sum] + count[sum];
	}
	masks = new Uint16Array(total);
	const fill = off.slice(0, S);
	masks[fill[0]++] = total - 1;
	for (let m = 0; m < total - 1; m++) masks[fill[sums[m]]++] = cellMask[m];
	return { off, masks, legacy: false };
}
const options = (ord, sum) => ord.off[sum + 1] - ord.off[sum];
// Digit slots [sum, count, sum, count, ...], most significant first: non-power-of-2 counts,
// then powers of 2, each by count then sum (custom.html's buildRadix). Only the count sums
// 0, step, 2 step, ... a cycle shows get digits.
function buildRadix(ord, step = 1, count = ord.off.length - 1) {
	const keys = [];
	for (let sum = 0; sum < ord.off.length - 1; sum += step) {
		const m = options(ord, sum);
		if (m > 1 && sum / step < count) keys.push(((m & (m - 1)) === 0 ? 1 << 26 : 0) + m * 8192 + sum);
	}
	const sorted = Uint32Array.from(keys).sort(), slots = new Uint16Array(2 * sorted.length);
	sorted.forEach((k, i) => { slots[2 * i] = k % 8192; slots[2 * i + 1] = (k >> 13) % 8192; });
	return slots;
}
const engine = face => {
	const ordering = buildOrdering(face), S = face.W * face.H;
	return { face, S, ordering, radix: { [S]: buildRadix(ordering) } };
};
// a full face is one minute when it can be: S a multiple of the states per minute
const defaultMod = (S, speed = 1) => S % (60 * speed) === 0 ? 60 * speed : S;

// Display modes as on the web: [tick numerator, denominator (s), states per cycle]: seconds
// (mod per cycle), minutes as the elapsed share of the hour (steps of 1 h / S), and the hour panel: "12" a 12-hour dial (lit area =
// elapsed share of 12 h), "day" a 24-hour dial, "24" the hour 0-23 as a sum of weights.
// "auto" follows the watch's 12/24h setting.
const hourPanel = (cfg, hour12) => cfg.hours === "auto" ? (hour12 ? "12" : "day") : cfg.hours;
function modeParams(S, cfg, mode, hour12) {
	if (mode === 0) return [1, cfg.speed, cfg.mod || defaultMod(S, cfg.speed)]; // speed states per second
	if (mode === 1) return [3600, S, S];
	const h = hourPanel(cfg, hour12);
	return h === "24" ? [3600, 1, 24] : [h === "day" ? 86400 : 43200, S, S];
}

// Mirrors custom.html's faceState: cycles counted from origin (UTC) plus offset years. Like
// Wallpaper Engine, the minute and hour modes show local time (phone timezone incl. DST).
function clockState(eng, nowMs, cfg, mode = 0, local = null, hour12 = true) {
	const { S, ordering } = eng;
	const [num, den, mod] = modeParams(S, cfg, mode, hour12);
	const step = S % mod === 0 ? S / mod : 1;
	// the default face keeps all 60 digits when it shows 0..mod-1 (its hours=24 panel)
	const key = mod === S || (ordering.legacy && step === 1) ? S : mod;
	const slots = eng.radix[key] ??= buildRadix(ordering, step, mod);
	const ms = divmod(mul(big(nowMs - cfg.origin), big(den)), num * 1000).q;
	const { q: cycle, r } = divmod(add(ms, mul(cfg.offset, big(31536000 * den / num))), mod);
	const ord = mode === 0 || !local ? r : mode === 1 ? Math.floor((local.getMinutes() * 60 + local.getSeconds()) * S / 3600)
		: num === 3600 ? local.getHours()
		: Math.floor(((num === 86400 ? local.getHours() : local.getHours() % 12) * 3600 +
			local.getMinutes() * 60 + local.getSeconds()) * S / num);
	return { slots, cycle, sum: ord * step, key: mode + ":" + num + ":" + str(cycle) };
}
// digit per sum for this cycle: floor divmod of cycle * P + N gives the digits of k mod period
function cycleDigits(eng, st, cfg) {
	let x = add(mul(st.cycle, cfg.P), cfg.N);
	const d = new Uint16Array(eng.S);
	for (let i = st.slots.length - 2; i >= 0; i -= 2) {
		const { q, r } = divmod(x, st.slots[i + 1]);
		d[st.slots[i]] = r;
		x = q;
	}
	return d;
}
const option = (eng, sum, i) => eng.ordering.masks[eng.ordering.off[sum] + i];
const shownMask = (eng, st, digits) => option(eng, st.sum, digits[st.sum]);

// decimal integer string mod m (m < 2^48)
function strMod(s, m) {
	const neg = s[0] === "-";
	let r = 0;
	for (let i = neg || s[0] === "+" ? 1 : 0; i < s.length; i++)
		r = (r * 10 + s.charCodeAt(i) - 48) % m;
	return neg && r ? m - r : r;
}

// "WxH;w.x.y.a.b,...;colours" as tiled by the phone (src/pkjs/face.js); "" is the default face
function parseFace(text) {
	if (!text) return LEGACY;
	const [grid, list, colors] = text.split(";");
	const g = /^(\d+)x(\d+)$/.exec(grid);
	if (!g || !list || !/^[0-3]*$/.test(colors || "")) throw new Error("bad face");
	const W = +g[1], H = +g[2], cells = list.split(",").map(c => c.split(".").map(Number));
	if (cells.length > 12 || W * H > 420 || colors.length !== cells.length) throw new Error("face too big");
	const seen = new Uint8Array(W * H);
	for (const c of cells) {
		const [w, x, y, a, b] = c;
		if (c.length !== 5 || c.some(v => !Number.isInteger(v) || v < 0) || a * b !== w || x + a > W || y + b > H)
			throw new Error("bad cell");
		for (let r = y; r < y + b; r++) for (let k = x; k < x + a; k++) if (seen[r * W + k]++) throw new Error("cells overlap");
	}
	if (seen.some(v => !v)) throw new Error("cells leave a gap");
	return { W, H, cells, colors: colors.split("").map(Number) };
}

const DEFAULTS = { origin: "1970-01-01T00:00:00Z", P: "1", N: "0", offset: "0", hours: "auto", mono: "0", lit: "ff0000", unlit: "ffffff", line: "000000", labels: "lit", grid: "0", face: "", mod: "", speed: "1", readout: "0",
	size: "0", hands: "off", ticks: "hours", seconds: "1", hourcol: "ffff00", mincol: "ffffff", seccol: "ff0000", tickcol: "555555" };
const P_MAX = 900719925474099; // keeps strMod(N, P) exact

// String settings -> config with the face engine; throws on invalid input.
function parseConfig(s) {
	const origin = Date.parse(s.origin);
	if (isNaN(origin)) throw new Error("bad origin");
	if (!/^\d+$/.test(s.P) || !/^\d+$/.test(s.N) || !/^[+-]?\d+$/.test(s.offset))
		throw new Error("P, N, offset must be integers (P, N >= 0)");
	if (!["auto", "12", "day", "24"].includes(s.hours)) throw new Error("hours must be auto, 12, day or 24");
	const P = Number(s.P);
	if (P < 1 || P > P_MAX) throw new Error("P must be 1.." + P_MAX);
	const eng = engine(parseFace(s.face || ""));
	const mod = s.mod ? Number(s.mod) : 0;
	if (s.mod && !(/^\d+$/.test(s.mod) && mod >= 1 && eng.S % mod === 0)) throw new Error("mod must divide " + eng.S);
	if (!["off", "lit", "all"].includes(s.labels || "lit")) throw new Error("labels must be off, lit or all");
	if (!["1", "2"].includes(s.speed || "1")) throw new Error("speed must be 1 or 2");
	if (!["0", "1"].includes(s.readout || "0")) throw new Error("readout must be 0 or 1");
	if (!["0", "1", "2"].includes(s.size || "0")) throw new Error("size must be 0, 1 or 2");
	if (!["off", "edge"].includes(s.hands || "off")) throw new Error("hands must be off or edge");
	if (!["hours", "minutes"].includes(s.ticks || "hours")) throw new Error("ticks must be hours or minutes");
	if (!["0", "1"].includes(s.seconds || "1")) throw new Error("seconds must be 0 or 1");
	const rgb = hex => {
		if (!/^[0-9a-fA-F]{6}$/.test(hex)) throw new Error("colours are rrggbb");
		return [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16));
	};
	return {
		origin, P: big(P), N: big(strMod(s.N, P)), offset: bigStr(s.offset), // hraj.si: N >= P -> N % P
		hours: s.hours, mono: s.mono === "1", // mono: every cell lit / unlit in one colour
		lit: rgb(s.lit || DEFAULTS.lit), unlit: rgb(s.unlit || DEFAULTS.unlit), line: rgb(s.line || DEFAULTS.line),
		labels: s.labels || DEFAULTS.labels, grid: s.grid === "1", // hints: cell weights, unit grid
		mod, eng, speed: Number(s.speed || "1"), readout: s.readout === "1", // the time in digits, a spoiler
		size: Number(s.size || "0"), // units 15/15, 14/15 or 13/15 of the largest that fits
		// hands as marks in the black band around the cells
		hands: s.hands || "off", ticks: s.ticks || "hours", seconds: (s.seconds || "1") === "1",
		markColors: [s.hourcol, s.mincol, s.seccol, s.tickcol].map((c, i) => rgb(c || DEFAULTS[["hourcol", "mincol", "seccol", "tickcol"][i]]))
	};
}

// Square units, gap g between cells and around the frame, centred with black margins. size 1 or
// 2 shrinks the unit to 14/15 or 13/15 of the largest that fits, for a wider black border.
function gridLayout(face, W, H, round, size = 0) {
	const g = Math.max(2, Math.round(H / 76));
	let u = 40;
	for (; u > 1; u--) {
		const w = face.W * u + (face.W + 1) * g, h = face.H * u + (face.H + 1) * g;
		if (round ? w * w + h * h <= W * W : w <= W && h <= H) break;
	}
	u = Math.max(1, Math.floor(u * (15 - size) / 15));
	const GW = face.W * u + (face.W + 1) * g, GH = face.H * u + (face.H + 1) * g;
	const GX = (W - GW) >> 1, GY = (H - GH) >> 1;
	const cells = face.cells.map(([w, c, r, cs, rs]) => ({
		wt: w, cs, rs, x: GX + g + c * (u + g), y: GY + g + r * (u + g), w: cs * u + (cs - 1) * g, h: rs * u + (rs - 1) * g
	}));
	return { GX, GY, GW, GH, u, g, cells };
}

// A mark in the black band at deg clockwise from 12, on the ray from the grid centre: from
// `from` (share of the band, 0 = next to the cells) to the display edge. The angle ignores the
// dial's shape, so on a rectangle the ticks spread towards the corners. [x0, y0, x1, y1] or null.
function edgeSegment(geo, W, H, round, deg, from) {
	const a = deg * Math.PI / 180, dx = Math.sin(a), dy = -Math.cos(a);
	const px = geo.GX + geo.GW / 2, py = geo.GY + geo.GH / 2;
	const along = (lo, hi, p, d) => d > 1e-9 ? (hi - p) / d : d < -1e-9 ? (lo - p) / d : Infinity;
	const cells = Math.min(along(geo.GX + geo.g, geo.GX + geo.GW - geo.g, px, dx), along(geo.GY + geo.g, geo.GY + geo.GH - geo.g, py, dy));
	let screen;
	if (round) {
		const ox = px - W / 2, oy = py - H / 2, b = ox * dx + oy * dy;
		screen = -b + Math.sqrt(b * b - (ox * ox + oy * oy - W * W / 4));
	} else screen = Math.min(along(0, W, px, dx), along(0, H, py, dy));
	const t0 = cells + 1.5 + from * (screen - cells - 3), t1 = screen - 1.5;
	if (t1 <= t0) return null;
	return [px + t0 * dx, py + t0 * dy, px + t1 * dx, py + t1 * dy].map(Math.floor);
}
// --- end core ---

const KEYS = ["ORIGIN", "P", "N", "OFFSET", "HOURS", "MONO", "FACE", "MOD", "LIT", "UNLIT", "LABELS", "GRID", "LINE", "SPEED", "READOUT",
	"SIZE", "HANDS", "TICKS", "SECONDS", "HOURCOL", "MINCOL", "SECCOL", "TICKCOL"];
const NAMES = { ORIGIN: "origin", P: "P", N: "N", OFFSET: "offset", HOURS: "hours", MONO: "mono", LIT: "lit", UNLIT: "unlit", FACE: "face", MOD: "mod", LABELS: "labels", GRID: "grid", LINE: "line", SPEED: "speed", READOUT: "readout",
	SIZE: "size", HANDS: "hands", TICKS: "ticks", SECONDS: "seconds", HOURCOL: "hourcol", MINCOL: "mincol", SECCOL: "seccol", TICKCOL: "tickcol" };

function loadSettings() {
	try {
		const s = { ...DEFAULTS, ...JSON.parse(localStorage.getItem("now") ?? "{}") };
		return parseConfig(s);
	} catch (e) {
		console.log("settings reset: " + e.message);
		return parseConfig(DEFAULTS);
	}
}
let cfg = loadSettings();

// --- drawing ---
const render = new Poco(screen);
const W = render.width, H = render.height;
const ROUND = W === H && W >= 260; // gabbro (Round 2): fit the grid inside the circle

const bg = render.makeColor(0, 0, 0); // blends with the grid frame and the bezel
const frame = render.makeColor(0, 0, 0);
const white = render.makeColor(255, 255, 255);
const black = render.makeColor(0, 0, 0);
// custom.html's PALETTE: yellow, red, blue, dark (#303030 there, kept apart from the frame here)
const PALETTE = [render.makeColor(255, 255, 0), render.makeColor(255, 0, 0), render.makeColor(0, 0, 255), render.makeColor(85, 85, 85)];
// Hints for learning to read the face: the weight on lit (or all) cells, and a unit grid.
// Text and grid lines contrast with the fill: black on light, white on dark.
const RGB = [[255, 255, 0], [255, 0, 0], [0, 0, 255], [85, 85, 85]], WHITE = [255, 255, 255], BLACK = [0, 0, 0];
const labelFont = new render.Font("Gothic-Bold", 14);
const cellRGB = (r, on) => cfg.mono ? (on ? cfg.lit : cfg.unlit) : on ? RGB[r.pi] : WHITE;
const isLight = c => c[0] + c[1] + c[2] > 382;
// one Pebble colour step from the fill: bright channels darker, a dark grey to black
const faint = c => render.makeColor(...(c.every(v => v <= 85) ? BLACK : c.map(v => v === 255 ? 170 : v)));
const overlaps = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
function hints(r, on, box) {
	const c = cellRGB(r, on);
	if (cfg.grid) {
		const color = faint(c), step = geo.u + geo.g, at = (geo.g >> 1) - geo.g;
		for (let k = 1; k < r.cs; k++) render.fillRectangle(color, r.x + k * step + at, r.y, 1, r.h);
		for (let k = 1; k < r.rs; k++) render.fillRectangle(color, r.x, r.y + k * step + at, r.w, 1);
	}
	if (cfg.labels === "all" || (cfg.labels === "lit" && on)) {
		const text = String(r.wt), tw = render.getTextWidth(text, labelFont);
		// centred in the cell's top-left unit square (from 1 px in when wider than a unit)
		const x = r.x + Math.max(1, (geo.u - tw) >> 1);
		const y = r.y + ((geo.u - labelFont.height) >> 1) - 1;
		if (box && overlaps(box, { x, y, w: tw, h: labelFont.height })) return; // under the readout
		render.drawText(text, labelFont, isLight(c) ? black : white, x, y);
	}
}
// Readout in a 3x5 pixel font, rows top to bottom, 3 bits each (MSB left); ":" is one column.
const GLYPHS = [0o75557, 0o62227, 0o71747, 0o71717, 0o55711, 0o74717, 0o74757, 0o71111, 0o75757, 0o75717];
// runs of lit pixels in p units as [x, y, w], one row run each
function glyphRuns(text) {
	const runs = [];
	let x = 0;
	for (const ch of text) {
		if (ch === ":") { runs.push([x, 1, 1], [x, 3, 1]); x += 2; continue; }
		const g = GLYPHS[ch.charCodeAt(0) - 48];
		for (let row = 0; row < 5; row++) {
			const bits = g >> (3 * (4 - row)) & 7;
			for (let c = 0; c < 3; c++) {
				if (!(bits >> (2 - c) & 1)) continue;
				let w = 1;
				while (c + w < 3 && bits >> (2 - c - w) & 1) w++;
				runs.push([x + c, row, w]);
				c += w - 1;
			}
		}
		x += 4;
	}
	return { runs, w: x - 1 };
}
const pad2 = n => (n < 10 ? "0" : "") + n;
// hours and minutes; the seconds are the face itself
function readoutText(date) {
	const h = watch.hour12 ? (date.getHours() + 11) % 12 + 1 : date.getHours();
	return pad2(h) + ":" + pad2(date.getMinutes());
}
// Cut to each cell, black on light fills and white on dark: it inverts where it crosses a lit cell.
// (Intersected here: Poco's clip pop on Pebble doesn't restore the clip after a frame-buffer begin.)
function drawReadout({ runs }, box, mask) {
	const { rx, ry, p } = geo;
	for (let i = 0; i < geo.rects.length; i++) {
		const r = geo.rects[i];
		if (!overlaps(box, r)) continue;
		const color = isLight(cellRGB(r, mask & (1 << i))) ? black : white;
		for (const [x, y, n] of runs) {
			const x0 = Math.max(r.x, rx + x * p), x1 = Math.min(r.x + r.w, rx + (x + n) * p);
			const y0 = Math.max(r.y, ry + y * p), y1 = Math.min(r.y + r.h, ry + (y + 1) * p);
			if (x0 < x1 && y0 < y1) render.fillRectangle(color, x0, y0, x1 - x0, y1 - y0);
		}
	}
}

// mono: lit, unlit and line colours (the margins outside the grid stay black like the bezel),
// then the hour, minute and second marks and the ticks
const colors = () => [cfg.lit, cfg.unlit, cfg.line, ...cfg.markColors].map(c => render.makeColor(...c));

function layout(face) {
	const { GX, GY, GW, GH, u, g, cells } = gridLayout(face, W, H, ROUND, cfg.size);
	const rects = cells.map((r, i) => ({ ...r, color: PALETTE[face.colors[i]], pi: face.colors[i] }));
	// readout: "00:00" about half the grid wide; on the round display moved in along the
	// diagonal until its corners are on screen
	const tw = glyphRuns("00:00").w, p = Math.max(2, Math.floor(GW / 2 / tw));
	let rx = GX + g + p, ry = GY + g + p;
	const on = (x, y) => (2 * x - W) * (2 * x - W) + (2 * y - H) * (2 * y - H) <= (W - 2) * (W - 2);
	if (ROUND) while (!(on(rx, ry) && on(rx + tw * p, ry) && on(rx, ry + 5 * p))) { rx++; ry++; }
	return { GX, GY, GW, GH, rects, u, g, p, rx, ry };
}
// Ticks as [x0, y0, x1, y1, width] per tick: every hour, and with ticks=minutes shorter ones between
function tickTable() {
	if (cfg.hands !== "edge") return null;
	const t = new Int16Array(300); // typed: a JS array of 300 numbers is a fifth of the XS heap
	let n = 0;
	for (let i = 0; i < 60; i++) {
		const minor = i % 5 !== 0;
		if (minor && cfg.ticks !== "minutes") continue;
		const seg = edgeSegment(geo, W, H, ROUND, i * 6, minor ? .72 : cfg.ticks === "minutes" ? .3 : .5);
		if (!seg) continue;
		t.set(seg, n);
		t[n + 4] = 1;
		n += 5;
	}
	return t.subarray(0, n);
}
let geo = layout(cfg.eng.face), ticks = tickTable();
let [monoLit, monoUnlit, monoLine, hourColor, minColor, secColor, tickColor] = colors();

// The hour, minute and second marks (variant C): [deg, width, colour, segment] each
function marks(date) {
	if (cfg.hands !== "edge") return [];
	const m = date.getMinutes(), ms = [[((date.getHours() % 12) * 60 + m) / 2, 5, hourColor], [m * 6, 3, minColor]];
	if (cfg.seconds) ms.push([date.getSeconds() * 6, 2, secColor]);
	for (const k of ms) k.push(edgeSegment(geo, W, H, ROUND, k[0], 0));
	return ms;
}
// the pixels a mark can touch, round line caps included, within the display
function markBox([, w, , s]) {
	const x = Math.max(0, Math.min(s[0], s[2]) - w), y = Math.max(0, Math.min(s[1], s[3]) - w);
	return [x, y, Math.min(W, Math.max(s[0], s[2]) + w + 1) - x, Math.min(H, Math.max(s[1], s[3]) + w + 1) - y];
}

let digits = null, digitsK = "", lastMask = -1, lastText = "", lastMarks = [], full = true, mode = 0;

// Everything, back to front; Poco clips it to the area begin() was given. The marks run from the
// band into the cells' edge, so the cells drawn after them cut them off.
function paint(mask, glyphs, box, ms) {
	const { GX, GY, GW, GH, rects } = geo;
	render.fillRectangle(bg, 0, 0, W, H);
	render.fillRectangle(cfg.mono ? monoLine : frame, GX, GY, GW, GH);
	if (ticks) for (let i = 0; i < ticks.length; i += 5)
		render.drawLine(ticks[i], ticks[i + 1], ticks[i + 2], ticks[i + 3], tickColor, ticks[i + 4]);
	for (const [, w, c, s] of ms) if (s) render.drawLine(s[0], s[1], s[2], s[3], c, w);
	for (let i = 0; i < rects.length; i++) {
		const r = rects[i];
		const on = mask & (1 << i);
		render.fillRectangle(cfg.mono ? (on ? monoLit : monoUnlit) : on ? r.color : white, r.x, r.y, r.w, r.h);
		hints(r, on, box);
	}
	if (glyphs) drawReadout(glyphs, box, mask);
}

function draw(date) {
	const st = clockState(cfg.eng, date.getTime(), cfg, mode, date, watch.hour12);
	if (st.key !== digitsK) {
		digits = cycleDigits(cfg.eng, st, cfg);
		digitsK = st.key;
	}
	const mask = shownMask(cfg.eng, st, digits), text = cfg.readout ? readoutText(date) : "";
	const ms = marks(date);
	// areas to redraw: the grid when the cells change, and where a mark left or arrived
	const areas = [];
	if (full) areas.push([0, 0, W, H]);
	else {
		if (mask !== lastMask || text !== lastText) areas.push([geo.GX, geo.GY, geo.GW, geo.GH]);
		ms.forEach((k, i) => {
			const old = lastMarks[i];
			if (old && old[0] === k[0]) return;
			if (old && old[3]) areas.push(markBox(old));
			if (k[3]) areas.push(markBox(k));
		});
	}
	if (!areas.length) return;
	const glyphs = text && glyphRuns(text);
	const box = glyphs && { x: geo.rx, y: geo.ry, w: glyphs.w * geo.p, h: 5 * geo.p };
	for (const a of areas) {
		render.begin(a[0], a[1], a[2], a[3]);
		paint(mask, glyphs, box, ms);
		render.end();
	}
	full = false;
	lastMask = mask;
	lastText = text;
	lastMarks = ms;
}

// Seconds mode needs secondchange, and so do minutes when S > 60 (sub-minute steps) and the
// second mark; otherwise once a minute is enough (saves battery). At speed 2 a timer adds the half second.
let half = 0;
const onTime = e => {
	draw(e.date);
	if (mode === 0 && cfg.speed === 2) half = setTimeout(() => draw(new Date), 500);
};
let timeEvent = null;
function setMode(m) {
	clearTimeout(half);
	mode = m;
	digitsK = "";
	lastMask = -1;
	const ev = mode === 0 || (mode === 1 && cfg.eng.S > 60) || (cfg.hands === "edge" && cfg.seconds) ? "secondchange" : "minutechange";
	if (ev !== timeEvent) {
		if (timeEvent) watch.removeEventListener(timeEvent, onTime);
		timeEvent = ev;
		watch.addEventListener(ev, onTime); // also fires once right away
	} else {
		draw(new Date);
	}
}
setMode(0);
const nextMode = () => setMode((mode + 1) % 3);

// Flick the wrist to cycle the modes; PebbleOS doesn't deliver touch to watchfaces.
new Accelerometer({ onTap: nextMode });

// --- settings from the phone (config page in src/pkjs) ---
new Message({
	keys: KEYS,
	input: 768, // a few short strings and the face; the default takes 2 x 8 KB of app heap
	output: 64,
	onReadable() {
		const msg = this.read();
		const s = { ...DEFAULTS };
		msg.forEach((value, key) => {
			if (NAMES[key]) s[NAMES[key]] = String(value);
		});
		try {
			cfg = parseConfig(s);
			geo = layout(cfg.eng.face);
			ticks = tickTable();
			[monoLit, monoUnlit, monoLine, hourColor, minColor, secColor, tickColor] = colors();
			lastMarks = [];
			localStorage.setItem("now", JSON.stringify(s));
			full = true;
			setMode(mode); // the face's S decides the minute panel's events
			console.log("settings applied: " + JSON.stringify(s));
		} catch (e) {
			console.log("settings rejected: " + e.message);
		}
	},
	onWritable() {},
	onSuspend() {}
});
