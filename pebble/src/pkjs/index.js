// Phone side: settings page sent to the watch. The face is tiled and coloured here
// (face.js, as web/custom.html); the watch only gets the finished layout.
var faceText = require("./face").faceText;

var DEFAULTS = { origin: "1970-01-01T00:00:00Z", P: "1", N: "0", offset: "0", hours: "auto", mono: "0",
	speed: "1", lit: "ff0000", unlit: "ffffff", line: "000000", labels: "lit", grid: "0", readout: "0", bits: "", mod: "",
	size: "0", hands: "off", ticks: "hours", seconds: "1", hourcol: "ffff00", mincol: "ffffff", seccol: "ff0000", tickcol: "555555" };
// How the panel shows the 64 colours (index r*16 + g*4 + b, 2 bits each), from pebble-tool's
// screenshot colour correction (MIT)
var PANEL = "000000001e410043870068ca2b4a2c27514f16638d007dce5e98605c9b7257a5a24cb4db8ee3918ee69e8aebc084f5f14a161b48274840488a2f6bcc564e365454544f67904180d0759a64759d7671a6a469b5dd9ee5949de7a09becc295f6f299353f983e5a9556948f74d29d5b4d9d60649a70999587d5afa072aea382abababa7bae2c9e89dc9eaa7c7f0c8c3f9f7e35462e25874e16aa3de83dce66e6be6727ce37fa7e194dff1aa86f1ad93efb5b8ecc3ebffeeabfff1b5fff6d3ffffff";
// [lit, unlit, lines, name]: a preset only fills the three pickers, which stay editable
var MONO_PRESETS = [
	["ff0000", "ffffff", "000000", "red on white (web mono=1)"],
	["ffffff", "555555", "000000", "white on Mondrian black"],
	["000000", "ffffff", "aaaaaa", "ink on paper"],
	["ffffff", "000000", "000000", "silhouette: only the lit area"],
	["ffffff", "0000aa", "55aaff", "blueprint"]
];
var PRESETS = [
	["", "Classic 6×10: 1, 2, 4, 6, 12, 15, 20 (60 s)"],
	["1,2,4,6,9,12,20,30,36", "10×12: 1, 2, 4, 6, 9, 12, 20, 30, 36 (120)"]
];

function load() {
	var s = {};
	try {
		s = JSON.parse(localStorage.getItem("now") || "{}") || {};
	} catch (e) {}
	var r = {};
	for (var k in DEFAULTS) r[k] = typeof s[k] === "string" ? s[k] : DEFAULTS[k];
	return r;
}

function esc(v) {
	return String(v).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
}

function option(value, label, current) {
	return '<option value="' + esc(value) + '"' + (value === current ? " selected" : "") + ">" + esc(label) + "</option>";
}

// Runs in the settings page: live S, divisors for mod, primes P should avoid, validation.
function pageScript() {
	function v(id) { return document.getElementById(id).value.trim(); }
	function weights() {
		var b = v("bits") || "1,2,4,6,12,15,20";
		return b.split(",").map(function (w) { return Number(w); });
	}
	// subsets summing to each s mod S (the full face counts at 0)
	function counts(ws, S) {
		var c = [1];
		for (var s = 1; s <= S; s++) c.push(0);
		ws.forEach(function (w) { for (var s = S; s >= w; s--) c[s] += c[s - w]; });
		c[0] += c[S];
		return c.slice(0, S);
	}
	function check() {
		var ws = weights(), S = 0, reach = 0, e = "", sp = Number(v("speed")) || 1;
		ws.forEach(function (w) { S += w; });
		if (ws.some(function (w) { return !(w >= 1 && w % 1 === 0); })) e = "weights must be positive integers";
		else if (ws.length > 12) e = "at most 12 cells";
		else if (S > 420) e = "the weights may sum to at most 420";
		else ws.slice().sort(function (a, b) { return a - b; }).forEach(function (w) {
			if (!e && w > reach + 1) e = "no subset of the weights sums to " + (reach + 1);
			reach += w;
		});
		var divs = [];
		if (!e) for (var d = 1; d <= S; d++) if (S % d === 0) divs.push(d);
		document.getElementById("S").textContent = e ? "" : "S = " + S + "; mod divides S: " + divs.join(", ") +
			" (empty: " + (S % (60 * sp) ? S : 60 * sp) + ")";
		var primes = {};
		if (!e) counts(ws, S).forEach(function (m) {
			for (var p = 2; m > 1; p++) while (m % p === 0) { primes[p] = 1; m /= p; }
		});
		document.getElementById("Phint").textContent = "signature period; coprime with " +
			(Object.keys(primes).join(", ") || "everything") + " keeps the full period";
		var mod = v("mod");
		if (!e && mod && !(/^\d+$/.test(mod) && S % Number(mod) === 0)) e = "mod must divide " + S;
		return e;
	}
	// Colour rows: tapping one opens the 64-colour grid under it, previewed as the panel shows
	// the colours; a pick closes it.
	var panel = document.body.getAttribute("data-panel"), picker = document.getElementById("picker"), open = null;
	function nominal(i) {
		return [i >> 4, i >> 2 & 3, i & 3].map(function (c) { return ("0" + (c * 85).toString(16)).slice(-2); }).join("");
	}
	function shown(hex) {
		var i = parseInt(hex.substr(0, 2), 16) / 85 << 4 | parseInt(hex.substr(2, 2), 16) / 85 << 2 | parseInt(hex.substr(4, 2), 16) / 85;
		return "#" + panel.substr(6 * i, 6);
	}
	function rows() {
		[].forEach.call(document.querySelectorAll(".crow"), function (b) {
			var hex = document.getElementById(b.getAttribute("data-for")).value;
			b.querySelector("i").style.background = shown(hex);
			b.querySelector("code").textContent = "#" + hex;
			b.className = "crow" + (b.getAttribute("data-for") === open ? " open" : "");
		});
	}
	function pick(id) {
		open = open === id ? null : id;
		picker.hidden = !open;
		if (open) {
			var input = document.getElementById(open);
			input.parentNode.insertBefore(picker, input.nextSibling);
			picker.innerHTML = "";
			for (var i = 0; i < 64; i++) (function (i) {
				var b = document.createElement("button");
				b.type = "button";
				b.className = "sw" + (nominal(i) === input.value ? " on" : "");
				b.style.background = "#" + panel.substr(6 * i, 6);
				b.title = "#" + nominal(i);
				b.onclick = function () { input.value = nominal(i); pick(open); };
				picker.appendChild(b);
			})(i);
		}
		rows();
	}
	[].forEach.call(document.querySelectorAll(".crow"), function (b) {
		b.onclick = function () { pick(b.getAttribute("data-for")); };
	});
	[].forEach.call(document.querySelectorAll("[data-lit]"), function (b) {
		b.onclick = function () {
			document.getElementById("lit").value = b.getAttribute("data-lit");
			document.getElementById("unlit").value = b.getAttribute("data-unlit");
			document.getElementById("line").value = b.getAttribute("data-line");
			document.getElementById("mono").value = "1";
			rows();
		};
	});
	rows();
	var hands = document.getElementById("hands");
	hands.onchange = function () { document.getElementById("handsopts").hidden = hands.value === "off"; };
	hands.onchange();
	document.getElementById("preset").onchange = function () {
		if (this.value !== "-") document.getElementById("bits").value = this.value;
		check();
	};
	document.getElementById("bits").oninput = check;
	document.getElementById("mod").oninput = check;
	document.getElementById("speed").onchange = check;
	check();
	document.getElementById("save").onclick = function () {
		var s = { origin: v("origin"), offset: v("offset"), P: v("P"), N: v("N"), hours: v("hours"),
			mono: v("mono"), lit: v("lit"), unlit: v("unlit"), line: v("line"), labels: v("labels"), grid: v("grid"), readout: v("readout"), bits: v("bits").replace(/\s+/g, ""), mod: v("mod"), speed: v("speed"),
			size: v("size"), hands: v("hands"), ticks: v("ticks"), seconds: v("seconds"), hourcol: v("hourcol"), mincol: v("mincol"), seccol: v("seccol"), tickcol: v("tickcol") }, e = check();
		if (e) {}
		else if (isNaN(Date.parse(s.origin))) e = "origin is not a valid date";
		else if (!/^-?\d+$/.test(s.offset)) e = "offset must be an integer";
		else if (!/^\d+$/.test(s.P) || s.P.replace(/^0+/, "") === "") e = "P must be a positive integer";
		else if (!/^\d+$/.test(s.N)) e = "N must be a non-negative integer";
		if (e) { document.getElementById("err").textContent = e; return; }
		// the emulator passes return_to; the phone app expects pebblejs://close#
		var r = new URLSearchParams(location.search).get("return_to") || "pebblejs://close#";
		location.href = r + encodeURIComponent(JSON.stringify(s));
	};
}

// a colour as a row with its swatch; the grid opens under it on demand
function colorRow(id, label, value) {
	return '<button type="button" class="crow" data-for="' + id + '"><i></i><span>' + esc(label) + '</span><code></code></button>' +
		'<input type="hidden" id="' + id + '" value="' + esc(value) + '">';
}

function page(s) {
	var known = PRESETS.some(function (p) { return p[0] === s.bits; });
	var sel = 'style="width:100%;font-size:16px;padding:8px"';
	return '<!doctype html><html><head><meta charset="utf-8">' +
		'<meta name="viewport" content="width=device-width,initial-scale=1">' +
		'<title>Now</title><style>' +
		'body{font-family:sans-serif;margin:16px;background:#e8e8e8;color:#1e1e1e}' +
		'label{display:block;margin:14px 0 4px;font-weight:bold}' +
		'input{width:100%;box-sizing:border-box;font-size:16px;padding:8px}' +
		'small{color:#555;display:block}#err{color:#c00;margin-top:12px}' +
		'button{margin-top:20px;width:100%;font-size:18px;padding:12px;border:0;background:#1e1e1e;color:#fff}' +
		'.grid{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin:4px 0 8px}.grid[hidden]{display:none}' +
		'.crow{display:flex;align-items:center;gap:10px;margin-top:6px;padding:8px 10px;font-size:16px;text-align:left;' +
		'background:#fff;color:#1e1e1e;border:1px solid #bbb}.crow.open{border-color:#1e1e1e}' +
		'.crow i{flex:none;width:24px;height:24px;border:1px solid #888}.crow code{margin-left:auto;color:#555}' +
		'.grid button.sw{margin:0;padding:0;aspect-ratio:1;border:1px solid #888}' +
		'.grid button.sw.on{outline:3px solid #1e1e1e;outline-offset:1px;position:relative}' +
		'.presets button{margin-top:6px;font-size:15px;padding:8px;background:#555}' +
		'</style></head><body data-panel="' + PANEL + '"><h2>Now</h2>' +
		'<label>reading hints</label><select id="labels" ' + sel + '>' +
		option("lit", "Numbers on lit cells", s.labels) +
		option("all", "Numbers on all cells", s.labels) +
		option("off", "No numbers", s.labels) + '</select>' +
		'<select id="grid" style="width:100%;font-size:16px;padding:8px;margin-top:6px">' +
		option("0", "No grid", s.grid) +
		option("1", "Faint unit grid: a cell\'s weight is its number of squares", s.grid) + '</select>' +
		'<select id="readout" style="width:100%;font-size:16px;padding:8px;margin-top:6px">' +
		option("0", "No digits", s.readout) +
		option("1", "Spoiler: the time in digits, top left", s.readout) + '</select>' +
		'<select id="hands" style="width:100%;font-size:16px;padding:8px;margin-top:6px">' +
		option("off", "No hands", s.hands) +
		option("edge", "Marks at the edge, where the hands would point", s.hands) + '</select>' +
		'<div id="handsopts">' +
		'<select id="ticks" style="width:100%;font-size:16px;padding:8px;margin-top:6px">' +
		option("hours", "Ticks at the hours", s.ticks) +
		option("minutes", "Ticks at the hours and minutes", s.ticks) + '</select>' +
		'<select id="seconds" style="width:100%;font-size:16px;padding:8px;margin-top:6px">' +
		option("1", "Second mark", s.seconds) +
		option("0", "No second mark", s.seconds) + '</select>' +
		colorRow("hourcol", "hour mark", s.hourcol) + colorRow("mincol", "minute mark", s.mincol) +
		colorRow("seccol", "second mark", s.seccol) + colorRow("tickcol", "ticks", s.tickcol) +
		'<small>the marks sit in the black band around the grid; ticks show where the hours are</small></div>' +
		'<small>Add up the numbers on the coloured cells: that is the second, out of 60. ' +
		'On a 120 face it is twice the second. Minutes and hours show the elapsed share of the hour ' +
		'and of 12 or 24 hours. Turn the hints off once you can read it.</small>' +
		'<label>face</label><select id="preset" ' + sel + '>' +
		PRESETS.map(function (p) { return option(p[0], p[1], s.bits); }).join("") +
		option("-", "Own weights…", known ? "" : "-") + '</select>' +
		'<label>cell weights</label><input id="bits" value="' + esc(s.bits) + '" placeholder="1,2,4,6,12,15,20">' +
		'<small>complete: every sum 0..S is a subset; tiled to fit the display</small>' +
		'<label>size</label><select id="size" ' + sel + '>' +
		option("0", "As large as the display allows", s.size) +
		option("1", "A little smaller (unit 14/15)", s.size) +
		option("2", "Smaller, with a wide black border (unit 13/15)", s.size) + '</select>' +
		'<small>more room around the grid, e.g. for the ticks of the hands</small>' +
		'<label>speed</label><select id="speed" ' + sel + '>' +
		option("1", "1 state per second", s.speed) +
		option("2", "2 states per second (uses more battery)", s.speed) + '</select>' +
		'<label>mod (states per cycle)</label><input id="mod" inputmode="numeric" value="' + esc(s.mod) + '">' +
		'<small id="S"></small>' +
		'<label>origin</label><input id="origin" value="' + esc(s.origin) + '">' +
		'<small>ISO 8601, e.g. 2023-05-17T08:13:00Z</small>' +
		'<label>offset (years)</label><input id="offset" inputmode="numeric" value="' + esc(s.offset) + '">' +
		'<label>P</label><input id="P" inputmode="numeric" value="' + esc(s.P) + '">' +
		'<small id="Phint"></small>' +
		'<label>N</label><input id="N" inputmode="numeric" value="' + esc(s.N) + '">' +
		'<small>signature value, 0 &le; N &lt; P</small>' +
		'<label>hour panel</label><select id="hours" ' + sel + '>' +
		option("auto", "Follow the watch: 12h → 12-hour dial, 24h → 24-hour dial", s.hours) +
		option("12", "12-hour dial: lit area = share of 12 h", s.hours) +
		option("day", "24-hour dial: lit area = share of the day", s.hours) +
		option("24", "24 hours: hour as a sum of weights", s.hours) + '</select>' +
		'<label>colours</label><select id="mono" ' + sel + '>' +
		option("0", "Mondrian: yellow, red, blue, grey", s.mono) +
		option("1", "Mono: two colours below", s.mono) + '</select>' +
		'<div class="presets">' + MONO_PRESETS.map(function (p) {
			return '<button type="button" data-lit="' + p[0] + '" data-unlit="' + p[1] + '" data-line="' + p[2] + '">' + esc(p[3]) + '</button>';
		}).join("") + '</div>' +
		colorRow("lit", "mono: lit cells", s.lit) + colorRow("unlit", "mono: unlit cells", s.unlit) + colorRow("line", "mono: lines", s.line) +
		'<small>lines in a cell colour merge those cells: same as unlit leaves only the lit shapes. ' +
		'Tap a colour to pick from the 64 the watch shows, previewed as the panel renders them.</small>' +
		'<div class="grid" id="picker" hidden></div>' +
		'<div id="err"></div><button id="save">Save</button>' +
		'<script>(' + pageScript.toString() + ')();</script></body></html>';
}

// width / height of the display, for the grid nearest its shape
function displayShape() {
	try {
		var w = Pebble.getActiveWatchInfo && Pebble.getActiveWatchInfo();
		if (w && w.platform === "gabbro") return 1;
	} catch (e) {}
	return 200 / 228;
}

function send(s) {
	var face;
	try {
		face = faceText(s.bits, displayShape());
	} catch (e) {
		console.log("face not tiled: " + e.message);
		return;
	}
	Pebble.sendAppMessage({ ORIGIN: s.origin, P: s.P, N: s.N, OFFSET: s.offset, HOURS: s.hours || "auto",
		MONO: s.mono || "0", LIT: s.lit || DEFAULTS.lit, UNLIT: s.unlit || DEFAULTS.unlit, LINE: s.line || DEFAULTS.line,
		LABELS: s.labels || DEFAULTS.labels, GRID: s.grid || DEFAULTS.grid, READOUT: s.readout || DEFAULTS.readout, FACE: face, MOD: s.mod || "", SPEED: s.speed || DEFAULTS.speed,
		SIZE: s.size || DEFAULTS.size, HANDS: s.hands || DEFAULTS.hands, TICKS: s.ticks || DEFAULTS.ticks, SECONDS: s.seconds || DEFAULTS.seconds,
		HOURCOL: s.hourcol || DEFAULTS.hourcol, MINCOL: s.mincol || DEFAULTS.mincol, SECCOL: s.seccol || DEFAULTS.seccol, TICKCOL: s.tickcol || DEFAULTS.tickcol },
		function () { console.log("settings sent: face " + (face || "default")); },
		function (e) { console.log("settings send failed: " + JSON.stringify(e)); });
}

Pebble.addEventListener("ready", function () {
	console.log("Now: phone side ready");
});

Pebble.addEventListener("showConfiguration", function () {
	Pebble.openURL("data:text/html;charset=utf-8," + encodeURIComponent(page(load())));
});

Pebble.addEventListener("webviewclosed", function (e) {
	if (!e || !e.response) return;
	var s;
	try {
		s = JSON.parse(decodeURIComponent(e.response));
	} catch (err) {
		console.log("bad config response");
		return;
	}
	localStorage.setItem("now", JSON.stringify(s));
	send(s);
});
