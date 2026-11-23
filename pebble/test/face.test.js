// Checks the watch core (src/embeddedjs/main.js) against web/custom.html on faces other than
// the default one: every mode, mod = each divisor of S, random origin/offset/P/N and times.
// Usage: TZ=Europe/Prague node test/face.test.js
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const root = path.join(__dirname, '..', '..');
const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'embeddedjs', 'main.js'), 'utf8');
const W = new Function(src.split('// --- core (shared with the node tests) ---')[1].split('// --- end core ---')[0] +
	'; return { clockState, cycleDigits, shownMask, parseConfig, bigStr, str, add, mul, divmod, big, gridLayout, edgeSegment };')();
const html = fs.readFileSync(path.join(root, 'web', 'custom.html'), 'utf8');
const C = new Function(html.split('// --- core (shared with web/custom.test.js) ---')[1].split('// --- end core ---')[0] +
	'; return { buildOrdering, buildRadix, faceState, faceFromBits, mondrianColors };')();

let seed = 11;
const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const digits = d => String(BigInt(Array.from({ length: d }, () => Math.floor(rnd() * 10)).join('')));

// big integers against BigInt
for (let i = 0; i < 3000; i++) {
	const a = (rnd() < 0.5 ? "-" : "") + digits(1 + Math.floor(rnd() * 30)), b = (rnd() < 0.5 ? "-" : "") + digits(1 + Math.floor(rnd() * 20));
	const m = 1 + Math.floor(rnd() * 5e7);
	const A = BigInt(a), B = BigInt(b), M = BigInt(m);
	assert.strictEqual(W.str(W.add(W.bigStr(a), W.bigStr(b))), String(A + B));
	assert.strictEqual(W.str(W.mul(W.bigStr(a), W.bigStr(b))), String(A * B));
	const { q, r } = W.divmod(W.bigStr(a), m);
	const R = ((A % M) + M) % M;
	assert.strictEqual(W.str(q), String((A - R) / M));
	assert.strictEqual(r, Number(R));
}
console.log('big integers ok');

const faces = [
	['1,2,4,6,9,12,20,30,36', 200 / 228],
	['1,2,4,6,12,16,30,49', 200 / 228],   // fastest digit on an odd sum
	['1,2,4,6,12,15,20,30', 200 / 228],   // S = 90
	['1,2,4,6,9,12,20,30,36', 1],         // Round 2
	['1,2,4,8,15,30,56,108,196', null],   // S = 420
];
const origins = ["1970-01-01T00:00:00Z", "2023-05-17T08:13:00Z", "-002000-01-01T00:00:00Z"];
let n = 0;
for (const [bits, shape] of faces) {
	const face = C.faceFromBits(bits, 1, shape);
	const S = face.W * face.H;
	const text = `${face.W}x${face.H};${face.cells.map(c => c.join('.')).join(',')};${C.mondrianColors(face.cells).join('')}`;
	const ordering = C.buildOrdering(face), radix = C.buildRadix(ordering);
	const divisors = [...Array(S).keys()].map(i => i + 1).filter(d => S % d === 0);
	for (let i = 0; i < 300; i++) {
		const s = {
			origin: origins[i % 3], P: String([1, 7, 49, 1000003, 11 * 13 * 17][i % 5]), N: digits(12),
			offset: [ "0", "5", "-3", "88000000000", digits(20)][(i >> 1) % 5],
			hours: ["auto", "12", "day", "24"][i % 4], mono: "0", face: text, mod: i % 4 ? String(divisors[i % divisors.length]) : "", speed: (i >> 3) % 2 ? "2" : "1"
		};
		const cfg = W.parseConfig(s);
		const P = BigInt(s.P);
		const ctx = { S, ordering, radix, originMs: Date.parse(s.origin), offsetYears: BigInt(s.offset), P, N: BigInt(s.N) % P };
		const sp = BigInt(s.speed), mod = BigInt(s.mod || (S % (60 * Number(sp)) === 0 ? 60 * Number(sp) : S));
		const hour12 = (i >> 2) % 2 === 0, panel = s.hours === "auto" ? (hour12 ? "12" : "day") : s.hours;
		const modes = [[1n, sp, mod], [3600n, BigInt(S), BigInt(S)], panel === "24" ? [3600n, 1n, 24n] : [panel === "day" ? 86400n : 43200n, BigInt(S), BigInt(S)]];
		const base = Date.parse("2026-11-20T12:00:00Z") + (rnd() - 0.5) * 4e11;
		for (let mode = 0; mode < 3; mode++) for (let d = 0; d < 3; d++) {
			const now = Math.floor(base + d * 37000);
			const local = new Date(now);
			const st = W.clockState(cfg.eng, now, cfg, mode, local, hour12);
			const mask = W.shownMask(cfg.eng, st, W.cycleDigits(cfg.eng, st, cfg));
			const wall = mode === 0 ? null : mode === 1 ? Math.floor((local.getMinutes() * 60 + local.getSeconds()) * S / 3600) : panel === "24" ? local.getHours()
				: Math.floor(((panel === "day" ? local.getHours() : local.getHours() % 12) * 3600 + local.getMinutes() * 60 + local.getSeconds()) * S / (panel === "day" ? 86400 : 43200));
			const want = C.faceState(ctx, now, ...modes[mode], wall).slice().sort((a, b) => a - b);
			const got = face.cells.map((c, j) => j).filter(j => mask & (1 << j));
			assert.deepStrictEqual(got, want, `${bits} ${JSON.stringify(s)} now=${now} mode=${mode}`);
			n++;
		}
	}
	console.log(`  ${bits} on ${face.W}x${face.H}: ok`);
}
console.log(`core vs web/custom.html (TZ=${process.env.TZ || "system"}): ${n} checks, 0 mismatches`);

// settings that must be refused
const ok = { origin: "1970-01-01T00:00:00Z", P: "1", N: "0", offset: "0", hours: "auto", mono: "0", face: "", mod: "" };
assert.throws(() => W.parseConfig({ ...ok, mod: "7" }), /divide/);
assert.throws(() => W.parseConfig({ ...ok, hours: "13" }), /hours/);
assert.throws(() => W.parseConfig({ ...ok, labels: "some" }), /labels/);
assert.strictEqual(W.parseConfig({ ...ok, grid: "1" }).grid, true);
assert.throws(() => W.parseConfig({ ...ok, speed: "3" }), /speed/);
assert.throws(() => W.parseConfig({ ...ok, readout: "2" }), /readout/);
assert.strictEqual(W.parseConfig({ ...ok, readout: "1" }).readout, true);
assert.strictEqual(W.parseConfig(ok).readout, false);
assert.deepStrictEqual(W.parseConfig({ ...ok, line: "aaaaaa" }).line, [170, 170, 170]);
assert.deepStrictEqual(W.parseConfig(ok).line, [0, 0, 0]);
assert.throws(() => W.parseConfig({ ...ok, face: "2x2;2.0.0.2.1,2.0.1.2.1;00" }), /complete/);
assert.throws(() => W.parseConfig({ ...ok, face: "2x2;2.0.0.2.1,1.0.1.1.1;00" }), /gap/);
assert.strictEqual(W.parseConfig({ ...ok, mod: "30" }).mod, 30);
assert.deepStrictEqual(W.parseConfig({ ...ok, lit: "FFffFF", unlit: "555555" }).unlit, [85, 85, 85]);
assert.throws(() => W.parseConfig({ ...ok, lit: "red" }), /rrggbb/);
assert.throws(() => W.parseConfig({ ...ok, size: "3" }), /size/);
assert.strictEqual(W.parseConfig({ ...ok, size: "2" }).size, 2);
assert.strictEqual(W.parseConfig(ok).size, 0);
assert.throws(() => W.parseConfig({ ...ok, hands: "inside" }), /hands/);
assert.throws(() => W.parseConfig({ ...ok, ticks: "none" }), /ticks/);
assert.throws(() => W.parseConfig({ ...ok, seconds: "2" }), /seconds/);
assert.throws(() => W.parseConfig({ ...ok, seccol: "f00" }), /rrggbb/);
{
	const d = W.parseConfig(ok), e = W.parseConfig({ ...ok, hands: "edge", ticks: "minutes", seconds: "0", tickcol: "aaaaaa" });
	assert.deepStrictEqual([d.hands, d.ticks, d.seconds], ["off", "hours", true]);
	assert.deepStrictEqual(d.markColors, [[255, 255, 0], [255, 255, 255], [255, 0, 0], [85, 85, 85]]);
	assert.deepStrictEqual([e.hands, e.ticks, e.seconds, e.markColors[3]], ["edge", "minutes", false, [170, 170, 170]]);
}
console.log('settings validation ok');

// Marks in the band: on both displays and several faces, every mark starts outside the cells,
// ends on screen and points along its angle from the grid centre.
for (const [W_, H_, round] of [[200, 228, false], [260, 260, true]]) {
	for (const bits of ['1,2,4,6,9,12,20,30,36', '1,2,4,6,12,15,20', '1,2,4,6,12,16,30,49']) for (const size of [0, 1, 2]) {
		const face = C.faceFromBits(bits, 1, W_ / H_), geo = W.gridLayout(face, W_, H_, round, size);
		const cx = geo.GX + geo.GW / 2, cy = geo.GY + geo.GH / 2;
		const inCells = (x, y) => x >= geo.GX + geo.g && x < geo.GX + geo.GW - geo.g && y >= geo.GY + geo.g && y < geo.GY + geo.GH - geo.g;
		const onScreen = (x, y) => round ? (2 * x + 1 - W_) ** 2 + (2 * y + 1 - H_) ** 2 <= W_ * W_ : x >= 0 && x < W_ && y >= 0 && y < H_;
		for (let deg = 0; deg < 360; deg += 0.5) for (const from of [0, .5]) {
			const s = W.edgeSegment(geo, W_, H_, round, deg, from);
			if (!s) continue;
			assert(!inCells(s[0], s[1]) && !inCells(s[2], s[3]), `${bits} ${deg}° starts in the cells`);
			assert(onScreen(s[2], s[3]), `${bits} ${deg}° ends off screen`);
			const a = Math.atan2(s[2] + .5 - cx, -(s[3] + .5 - cy)) * 180 / Math.PI;
			assert(Math.abs(((a - deg) % 360 + 540) % 360 - 180) < 3, `${bits} ${deg}° points to ${a}°`);
		}
	}
}
{ // the 10 x 12 face's centre is the 1-cell's top-left corner, half a pixel off the display's
	const geo = W.gridLayout(C.faceFromBits('1,2,4,6,9,12,20,30,36', 1, 200 / 228), 200, 228, false);
	const one = geo.cells.find(c => c.wt === 1);
	assert.deepStrictEqual([geo.GX + geo.GW / 2, geo.GY + geo.GH / 2], [99.5, 113.5]);
	assert.deepStrictEqual([one.x - geo.g / 2, one.y - geo.g / 2], [99.5, 113.5]);
}
// size: units 15/15, 14/15 and 13/15 of the largest that fits
for (const [bits, W_, H_, round, units] of [['1,2,4,6,9,12,20,30,36', 200, 228, false, [15, 14, 13]], ['1,2,4,6,12,15,20', 200, 228, false, [19, 17, 16]],
	['1,2,4,6,9,12,20,30,36', 260, 260, true, [13, 12, 11]]]) {
	const face = C.faceFromBits(bits, 1, W_ / H_);
	assert.deepStrictEqual([0, 1, 2].map(size => W.gridLayout(face, W_, H_, round, size).u), units, bits);
}
console.log('edge marks ok');

// the phone's copy of the tiling (src/pkjs/face.js) gives the faces used above
const F = require(path.join(__dirname, '..', 'src', 'pkjs', 'face.js'));
for (const [bits, shape] of [...faces, ['1,2,4,8,9,16,20,60', 200 / 228], ['20,15,12,6,4,2,1', 200 / 228], ['1,2,4,6,12,15,20', 1]]) {
	const face = C.faceFromBits(bits, 1, shape);
	const legacy = bits.split(',').map(Number).sort((a, b) => a - b).join() === '1,2,4,6,12,15,20';
	const want = legacy ? '' : `${face.W}x${face.H};${face.cells.map(c => c.join('.')).join(',')};${C.mondrianColors(face.cells).join('')}`;
	assert.strictEqual(F.faceText(bits, shape), want, bits);
}
console.log('src/pkjs/face.js matches custom.html');
// ... and stays a verbatim copy
{
	const fjs = fs.readFileSync(path.join(__dirname, '..', 'src', 'pkjs', 'face.js'), 'utf8');
	const fn = (text, name) => { const i = text.indexOf(`\nfunction ${name}(`); return text.slice(i, text.indexOf('\n}\n', i)); };
	for (const name of ['tile', 'faceFromBits', 'isLegacyLayout', 'adjacent', 'colorCells', 'mondrianColors'])
		assert.strictEqual(fn(fjs, name), fn(html, name).replace(/parseFace\(null, null\)/g, 'legacyFace()'), name);
}
console.log('src/pkjs/face.js is a verbatim copy');
