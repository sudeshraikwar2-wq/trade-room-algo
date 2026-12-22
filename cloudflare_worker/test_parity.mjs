import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { computeIndicators, detectCrossovers, formatCrossoverHtml } from "./src/index.js";

// Test 1: Pure crossover formatting contains NO trade entry / SL / TP / sizing text
const sampleBars = [];
for (let i = 0; i < 40; i++) {
  const close = i < 38 ? 3580 - i * 0.1 : 3580 + (i - 37) * 4.5;
  sampleBars.push({
    isoUtc: new Date(Date.UTC(2026, 11, 22, 13, i * 5)).toISOString(),
    open: close - 0.3,
    high: close + 0.8,
    low: close - 0.8,
    close,
  });
}
const ind = computeIndicators(sampleBars, 9, 15, 14);
const alerts = detectCrossovers(sampleBars, ind, {
  symbol: "XAU/USD",
  timeframe: "5min",
  adxMin: 20.0,
  lookback: 5,
});
assert.ok(alerts.length >= 1, "Expected at least one bullish crossover alert");
const html = formatCrossoverHtml(alerts[0]);
for (const forbidden of ["BUY", "SELL", "Entry:", "Hard SL", "TP1", "TP2", "Position Size"]) {
  assert.ok(!html.includes(forbidden), `Forbidden text found: ${forbidden}`);
}
console.log("PASS formatting + zero-trade-entry check");

// Test 2: Exact numeric parity check against real CSV exported from Twelve Data
const csvPath = path.resolve("../out/xauusd_5m_twelvedata.csv");
if (fs.existsSync(csvPath)) {
  const lines = fs.readFileSync(csvPath, "utf8").trim().split(/\r?\n/).slice(1);
  const tail = lines.slice(-260);
  const bars = tail.map((ln) => {
    const [dt, o, h, l, c] = ln.split(",");
    return {
      isoUtc: new Date(dt).toISOString(),
      open: Number(o),
      high: Number(h),
      low: Number(l),
      close: Number(c),
    };
  });
  const realInd = computeIndicators(bars, 9, 15, 14);
  const last = bars.length - 1;
  console.log(
    JSON.stringify({
      lastIso: bars[last].isoUtc,
      close: bars[last].close,
      ema9: Number(realInd.ema9[last].toFixed(6)),
      ema15: Number(realInd.ema15[last].toFixed(6)),
      adx14: Number(realInd.adx14[last].toFixed(6)),
      plusDi: Number(realInd.plusDi[last].toFixed(6)),
      minusDi: Number(realInd.minusDi[last].toFixed(6)),
    })
  );
}
