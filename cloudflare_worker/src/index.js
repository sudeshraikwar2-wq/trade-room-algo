/**
 * Cloudflare Worker: XAU/USD 5m 9/15 EMA Crossover + Wilder ADX(14) Telegram Alert Scanner
 *
 * - Runs 24/5 via Cloudflare Cron Trigger (`* / 5 * * * 1-5`) even when PC is completely OFF.
 * - Zero BUY/SELL entry, SL, TP, or sizing text — pure crossover + ADX trending alerts only.
 * - Evaluates strictly closed bars (drops forming bar) with monotonic KV duplicate-candle lock.
 * - Exact math parity with Python `core/indicators.py` (verified via test_parity.mjs).
 *
 * Required secrets (`wrangler secret put <NAME>`):
 *   - TWELVEDATA_API_KEY
 *   - TELEGRAM_BOT_TOKEN
 *   - TELEGRAM_CHAT_ID
 */

export function computeIndicators(bars, emaFast = 9, emaSlow = 15, adxPeriod = 14) {
  const n = bars.length;
  const ema9 = new Array(n).fill(0);
  const ema15 = new Array(n).fill(0);
  const plusDi = new Array(n).fill(0);
  const minusDi = new Array(n).fill(0);
  const adx14 = new Array(n).fill(0);

  if (n === 0) return { ema9, ema15, plusDi, minusDi, adx14 };

  const aFast = 2 / (emaFast + 1);
  const aSlow = 2 / (emaSlow + 1);
  const aWilder = 1 / adxPeriod;

  ema9[0] = bars[0].close;
  ema15[0] = bars[0].close;

  let trRma = bars[0].high - bars[0].low;
  let plusDmRma = 0;
  let minusDmRma = 0;
  let adxRma = null;

  for (let i = 1; i < n; i++) {
    const curr = bars[i];
    const prev = bars[i - 1];

    ema9[i] = aFast * curr.close + (1 - aFast) * ema9[i - 1];
    ema15[i] = aSlow * curr.close + (1 - aSlow) * ema15[i - 1];

    const tr = Math.max(
      curr.high - curr.low,
      Math.abs(curr.high - prev.close),
      Math.abs(curr.low - prev.close)
    );
    const upMove = curr.high - prev.high;
    const downMove = prev.low - curr.low;
    const plusDm = upMove > downMove && upMove > 0 ? upMove : 0;
    const minusDm = downMove > upMove && downMove > 0 ? downMove : 0;

    trRma = aWilder * tr + (1 - aWilder) * trRma;
    plusDmRma = aWilder * plusDm + (1 - aWilder) * plusDmRma;
    minusDmRma = aWilder * minusDm + (1 - aWilder) * minusDmRma;

    if (trRma > 0) {
      const pdi = 100 * (plusDmRma / trRma);
      const mdi = 100 * (minusDmRma / trRma);
      plusDi[i] = pdi;
      minusDi[i] = mdi;
      const sum = pdi + mdi;
      if (sum > 0) {
        const dx = 100 * (Math.abs(pdi - mdi) / sum);
        adxRma = adxRma === null ? dx : aWilder * dx + (1 - aWilder) * adxRma;
        adx14[i] = adxRma;
      } else if (adxRma !== null) {
        adx14[i] = adxRma;
      }
    } else if (adxRma !== null) {
      adx14[i] = adxRma;
    }
  }

  return { ema9, ema15, plusDi, minusDi, adx14 };
}

export function formatIst(isoUtc) {
  const dt = new Date(isoUtc);
  const parts = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).formatToParts(dt);
  const map = Object.fromEntries(parts.map((p) => [p.type, p.value]));
  return `${map.year}-${map.month}-${map.day} ${map.hour}:${map.minute} IST`;
}

export function formatCrossoverHtml(alert) {
  const badge =
    alert.direction === "BULLISH"
      ? "🟢 Bullish Cross (EMA 9 crossed ABOVE EMA 15)"
      : "🔴 Bearish Cross (EMA 9 crossed BELOW EMA 15)";
  return [
    `🔔 <b>${alert.symbol} — 9/15 EMA CROSSOVER + ADX ALERT</b>`,
    `<b>Cross:</b> ${badge}`,
    `<b>Timeframe:</b> ${alert.timeframe} (Closed Candle)`,
    `<b>Closed Bar:</b> ${formatIst(alert.candleIso)}`,
    ``,
    `<b>Close Price:</b> <code>${alert.close.toFixed(2)}</code>`,
    `<b>EMA 9:</b> <code>${alert.ema9.toFixed(2)}</code>`,
    `<b>EMA 15:</b> <code>${alert.ema15.toFixed(2)}</code>`,
    `<b>ADX(14):</b> <code>${alert.adx.toFixed(1)}</code> (Trending ≥ ${alert.adxMin.toFixed(1)})`,
    `<b>+DI / -DI:</b> <code>${alert.plusDi.toFixed(1)} / ${alert.minusDi.toFixed(1)}</code>`,
  ].join("\n");
}

function parseTwelveDataUtc(dtStr) {
  // Twelve Data returns "YYYY-MM-DD HH:MM:SS" when timezone=UTC
  return dtStr.includes("T") ? (dtStr.endsWith("Z") ? dtStr : `${dtStr}Z`) : `${dtStr.replace(" ", "T")}Z`;
}

export function detectCrossovers(closedBars, ind, opts) {
  const { symbol, timeframe, adxMin, lookback } = opts;
  const n = closedBars.length;
  const found = [];
  const start = Math.max(20, n - lookback);
  for (let i = start; i < n; i++) {
    const prevE9 = ind.ema9[i - 1];
    const prevE15 = ind.ema15[i - 1];
    const currE9 = ind.ema9[i];
    const currE15 = ind.ema15[i];
    const bull = prevE9 <= prevE15 && currE9 > currE15;
    const bear = prevE9 >= prevE15 && currE9 < currE15;
    if (!bull && !bear) continue;
    const adx = ind.adx14[i];
    if (adx < adxMin) continue;
    found.push({
      symbol,
      timeframe,
      direction: bull ? "BULLISH" : "BEARISH",
      candleIso: closedBars[i].isoUtc,
      close: closedBars[i].close,
      ema9: currE9,
      ema15: currE15,
      adx,
      adxMin,
      plusDi: ind.plusDi[i],
      minusDi: ind.minusDi[i],
    });
  }
  return found;
}

async function fetchTwelveData(env) {
  const symbol = env.SYMBOL || "XAU/USD";
  const interval = env.INTERVAL || "5min";
  const outputsize = env.OUTPUTSIZE || "260";
  const key = (env.TWELVEDATA_API_KEY || "").trim();
  if (!key) throw new Error("TWELVEDATA_API_KEY secret is not configured.");

  const url = new URL("https://api.twelvedata.com/time_series");
  url.searchParams.set("symbol", symbol);
  url.searchParams.set("interval", interval);
  url.searchParams.set("outputsize", outputsize);
  url.searchParams.set("timezone", "UTC");
  url.searchParams.set("apikey", key);

  const resp = await fetch(url.toString());
  if (!resp.ok) {
    throw new Error(`Twelve Data HTTP ${resp.status}`);
  }
  const data = await resp.json();
  if (data.status === "error" || !Array.isArray(data.values)) {
    throw new Error(`Twelve Data API error: ${data.message || "missing values"}`);
  }

  // Convert newest-first -> oldest-first chronological order
  return data.values
    .map((v) => ({
      isoUtc: parseTwelveDataUtc(v.datetime),
      open: Number(v.open),
      high: Number(v.high),
      low: Number(v.low),
      close: Number(v.close),
    }))
    .sort((a, b) => Date.parse(a.isoUtc) - Date.parse(b.isoUtc));
}

async function sendTelegram(env, htmlText) {
  const token = (env.TELEGRAM_BOT_TOKEN || "").trim();
  const chatId = (env.TELEGRAM_CHAT_ID || "").trim();
  if (!token || !chatId) {
    throw new Error("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID secret is not configured.");
  }
  const resp = await fetch(`https://api.telegram.org/bot${token}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chat_id: chatId, text: htmlText, parse_mode: "HTML" }),
  });
  if (!resp.ok) {
    throw new Error(`Telegram HTTP ${resp.status}`);
  }
  const data = await resp.json();
  if (!data.ok) throw new Error("Telegram API returned ok=false");
}

async function runScan(env) {
  const symbol = env.SYMBOL || "XAU/USD";
  const timeframe = env.INTERVAL || "5min";
  const adxMin = Number(env.ADX_MIN || "20.0");
  const emaFast = Number(env.EMA_FAST || "9");
  const emaSlow = Number(env.EMA_SLOW || "15");
  const lookback = Math.max(1, Number(env.CROSSOVER_LOOKBACK || "3"));

  const bars = await fetchTwelveData(env);
  if (bars.length < 30) {
    return { status: "insufficient_bars", count: bars.length };
  }

  // Zero repainting: drop live forming bar (last element)
  const closedBars = bars.slice(0, -1);
  const ind = computeIndicators(closedBars, emaFast, emaSlow, 14);
  const lastIdx = closedBars.length - 1;
  const lastBar = closedBars[lastIdx];

  const lockKey = `last_alert:${symbol}:CROSSOVER`;
  const lastAlertIso = env.STATE_KV ? await env.STATE_KV.get(lockKey) : null;
  const lastAlertMs = lastAlertIso ? Date.parse(lastAlertIso) : 0;

  const alerts = detectCrossovers(closedBars, ind, { symbol, timeframe, adxMin, lookback });
  let sentCount = 0;
  let newestSentIso = lastAlertIso;

  for (const alert of alerts) {
    const ms = Date.parse(alert.candleIso);
    if (ms <= lastAlertMs) continue;
    await sendTelegram(env, formatCrossoverHtml(alert));
    sentCount++;
    newestSentIso = alert.candleIso;
    if (env.STATE_KV) {
      await env.STATE_KV.put(lockKey, alert.candleIso);
    }
  }

  return {
    status: sentCount > 0 ? "alert_sent" : "no_new_crossover",
    sentCount,
    lastClosedIst: formatIst(lastBar.isoUtc),
    close: Number(lastBar.close.toFixed(2)),
    ema9: Number(ind.ema9[lastIdx].toFixed(2)),
    ema15: Number(ind.ema15[lastIdx].toFixed(2)),
    adx14: Number(ind.adx14[lastIdx].toFixed(2)),
    lastAlertIso: newestSentIso,
  };
}

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(
      runScan(env)
        .then((res) => console.log(JSON.stringify({ event: "cron_ok", cron: event.cron, ...res })))
        .catch((err) => console.error(JSON.stringify({ event: "cron_err", cron: event.cron, error: err.message })))
    );
  },

  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return Response.json({ ok: true, service: "xauusd-ema-adx-alerts", symbol: env.SYMBOL || "XAU/USD" });
    }
    const isAuthorized = async () => {
      if (!env.ADMIN_SECRET) return true;
      const provided = url.searchParams.get("key") || request.headers.get("x-admin-key") || "";
      const enc = new TextEncoder();
      const [a, b] = await Promise.all([
        crypto.subtle.digest("SHA-256", enc.encode(provided)),
        crypto.subtle.digest("SHA-256", enc.encode(env.ADMIN_SECRET)),
      ]);
      const va = new Uint8Array(a);
      const vb = new Uint8Array(b);
      let diff = 0;
      for (let i = 0; i < va.length; i++) diff |= va[i] ^ vb[i];
      return diff === 0;
    };
    if (url.pathname === "/check") {
      if (!(await isAuthorized())) return Response.json({ ok: false, error: "unauthorized" }, { status: 401 });
      try {
        const res = await runScan(env);
        return Response.json({ ok: true, ...res });
      } catch (err) {
        return Response.json({ ok: false, error: err.message }, { status: 500 });
      }
    }
    if (url.pathname === "/test") {
      if (!(await isAuthorized())) return Response.json({ ok: false, error: "unauthorized" }, { status: 401 });
      try {
        const msg = [
          `🔔 <b>CLOUDFLARE WORKER READY</b>`,
          `<b>Asset:</b> ${env.SYMBOL || "XAU/USD"} (${env.INTERVAL || "5min"})`,
          `<b>Condition:</b> 9/15 EMA Crossover AND ADX(14) ≥ ${env.ADX_MIN || "20.0"}`,
          `<b>Schedule:</b> Every 5 min, 24/5 (PC OFF supported)`,
        ].join("\n");
        await sendTelegram(env, msg);
        return Response.json({ ok: true, sent: true });
      } catch (err) {
        return Response.json({ ok: false, error: err.message }, { status: 500 });
      }
    }
    return Response.json({ ok: true, endpoints: ["/health", "/check", "/test"] });
  },
};
