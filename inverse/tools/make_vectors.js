// Run the clock page's own script against a fake browser and record what it shows.
// Usage: node tools/make_vectors.js [page.html] > vectors.json
const fs = require('fs'), path = require('path'), vm = require('vm');

const page = process.argv[2] || path.join(__dirname, '../../web/index.html');
const script = [...fs.readFileSync(page, 'utf8')
    .matchAll(/<script type="text\/javascript">([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
const CELLS = [1, 2, 4, 6, 12, 15, 20];

function openPage(query) {
    let now = 0, tick;
    const elements = {};
    const style = () => new Proxy({}, { get: (t, k) => t[k] ?? '', set: (t, k, v) => (t[k] = v, true) });
    const element = id => elements[id] ??= { id, style: style(), parentElement: { style: style() } };
    class FakeDate extends Date {
        constructor(...a) { a.length ? super(...a) : super(now); }
        static now() { return now; }
    }
    vm.runInNewContext(script, {
        URLSearchParams, BigInt, Math, parseInt, parseFloat, Object, console, Date: FakeDate,
        window: { location: { search: query }, addEventListener() {}, devicePixelRatio: 1 },
        document: {
            querySelector: () => element('clock'), getElementById: element,
            documentElement: { clientWidth: 800, clientHeight: 800 },
        },
        getComputedStyle: e => ({ backgroundColor: 'c' + e.id, rowGap: '6px', width: '300px', height: '500px' }),
        setInterval: f => { tick = f; },
    });
    return ms => {
        now = ms;
        tick();
        return CELLS.reduce((mask, c, bit) =>
            mask | (elements[c].style.backgroundColor !== '#FFFFFF' ? 1 << bit : 0), 0);
    };
}

// [query, minutes from the origin to 1970, P, N]
const YEAR0 = 719528 * 1440, Y2K = 10957 * 1440;
const cases = [
    ['', 0, 1, 0],
    ['?origin=2000-01-01T00:00:00Z', -Y2K, 1, 0],
    ['?origin=0000-01-01T00:00:00Z', YEAR0, 1, 0],
    ['?offset=1000', 1000 * 365 * 1440, 1, 0],
    ['?P=8191&N=1983', 0, 8191, 1983],
    ['?P=1234567&N=196', 0, 1234567, 196],
    ['?P=999999999989&N=12345', 0, 999999999989, 12345],
    ['?origin=2000-01-01T00:00:00Z&P=11&N=7', -Y2K, 11, 7],
];
const vectors = [];
for (const [query, shift, P, N] of cases) {
    const show = openPage(query);
    for (const minute of [29453760, 33333333, 40000001]) {
        const masks = Array.from({ length: 60 }, (_, s) => show((minute * 60 + s) * 1000 + 500));
        vectors.push({ query, elapsed: minute + shift, P: String(P), N: String(N), masks });
    }
}
console.log('[\n' + vectors.map(v => JSON.stringify(v)).join(',\n') + '\n]');
