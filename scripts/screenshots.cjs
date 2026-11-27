// Capture README screenshots of the running app (light, dark, mobile, admin).
// Usage: askudit serve --port 8077 & node scripts/screenshots.cjs http://localhost:8077
const { chromium } = require("playwright");
const path = require("path");

const BASE = process.argv[2] || "http://localhost:8077";
const OUT = path.join(__dirname, "..", "docs");
const TOKEN = process.env.ADMIN_TOKEN || "devtoken";

async function ask(page, text) {
  const before = await page.locator(".meta-row").count();
  await page.fill("#composer-input", text);
  await page.press("#composer-input", "Enter");
  await page.waitForFunction((n) => document.querySelectorAll(".meta-row").length > n, before, { timeout: 30000 });
  await page.waitForTimeout(300);
}

(async () => {
  const browser = await chromium.launch();
  for (const scheme of ["light", "dark"]) {
    const ctx = await browser.newContext({ viewport: { width: 1360, height: 860 }, deviceScaleFactor: 1.5, colorScheme: scheme, reducedMotion: "reduce" });
    const page = await ctx.newPage();
    await page.goto(BASE + "/", { waitUntil: "networkidle" });
    if (scheme === "light") {
      await ask(page, "What has Udit built with LangGraph?");
    } else {
      await ask(page, "Tell me about his RAG experience");
      await page.click(".meta-row .mini-btn:has-text('ms')");
      await page.evaluate(() => { const m = document.querySelector("#messages"); m.scrollTop = m.scrollHeight; });
    }
    await page.screenshot({ path: path.join(OUT, `screenshot-${scheme}.png`) });
    await ctx.close();
  }
  // mobile: job-fit flow
  const m = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, colorScheme: "light", reducedMotion: "reduce" });
  const mp = await m.newPage();
  await mp.goto(BASE + "/", { waitUntil: "networkidle" });
  await ask(mp, "What is his expected salary?");
  await mp.screenshot({ path: path.join(OUT, "screenshot-mobile.png") });
  await m.close();
  // admin dashboard
  const a = await browser.newContext({ viewport: { width: 1360, height: 900 }, deviceScaleFactor: 1, colorScheme: "light" });
  const ap = await a.newPage();
  await ap.goto(BASE + "/admin", { waitUntil: "networkidle" });
  await ap.fill("#token", TOKEN);
  await ap.click("#login-form button");
  await ap.waitForSelector("#app:not([hidden]) .card");
  await ap.waitForTimeout(300);
  await ap.screenshot({ path: path.join(OUT, "screenshot-admin.png"), fullPage: false });
  await browser.close();
  console.log("screenshots written to", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
