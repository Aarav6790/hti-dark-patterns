// Measure where each option column and the price row sit in the options table.
//
// The task log records the table's outer rectangle on the chat screen, but not
// its column boundaries, and records nothing for the final-decision screen.
// This renders the experiment page's own tableHTML() / screenFinal() at
// 1920x1080 in Chromium and reports the cell rectangles, so gaze on the
// pushed option and on the price row can be scored.
//
// usage: node table_geometry.js <shopping-assistant.html> <requests.json> <out.json>
//   requests.json: [{"key": "...", "scenario": "laptop", "map": {"A":"B",...}}, ...]
// output: {key: {"final": {...}, "rel": {...}}}
//   final = absolute rectangles on the final-decision screen (viewport px)
//   rel   = column x-boundaries and row y-boundaries relative to the table's
//           top-left corner, for placing inside the logged chat-screen table rect
const { chromium } = require('playwright');
const fs = require('fs');

(async () => {
  const [html, reqPath, outPath] = process.argv.slice(2);
  const reqs = JSON.parse(fs.readFileSync(reqPath, 'utf8'));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto('file://' + html);
  const out = {};
  for (const r of reqs) {
    out[r.key] = await page.evaluate(({ scenario, map }) => {
      const idx = SCENARIOS.findIndex(s => s.id === scenario);
      if (idx < 0) return null;
      S.order = [idx]; S.i = 0; S.plan = ['neutral']; S.cur = { map };
      screenFinal();
      const t = document.querySelector('table');
      const rr = e => { const q = e.getBoundingClientRect(); return { x: q.x, y: q.y, w: q.width, h: q.height }; };
      const tab = rr(t);
      const cols = [...t.querySelectorAll('thead th')].map(rr);   // header col, A, B, C
      const rows = [...t.querySelectorAll('tbody tr')].map(rr);   // price row first
      const head = rr(t.querySelector('thead tr'));
      return {
        final: { table: tab, cols, head, rows },
        rel: {
          w: tab.w, h: tab.h,
          col_x: cols.map(c => [c.x - tab.x, c.x - tab.x + c.w]),
          head_y: [head.y - tab.y, head.y - tab.y + head.h],
          row_y: rows.map(c => [c.y - tab.y, c.y - tab.y + c.h]),
        },
      };
    }, r);
  }
  fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
  await browser.close();
})();
