// Captures README screenshots from a production build: npm run build && npm run screenshots
// Uses the system Chrome (set CHROME_PATH to override).
import { spawn } from "node:child_process";
import { chromium } from "playwright-core";

const PORT = 4187;
const server = spawn("npx", ["vite", "preview", "--port", String(PORT), "--strictPort"], {
  stdio: "ignore",
  detached: true,
});
const base = `http://localhost:${PORT}/`;

async function waitForServer() {
  for (let i = 0; i < 50; i++) {
    try {
      if ((await fetch(base)).ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error("preview server did not start");
}

async function waitForStep(page, step) {
  for (let i = 0; i < 600; i++) {
    const s = (await page.textContent("#stats")).replace(/\s+/g, " ");
    const m = /(?:Step|步数)\s*(\d+)/.exec(s);
    if (m && Number(m[1]) >= step) return;
    await page.waitForTimeout(1000);
  }
}

async function capture(
  browser,
  {
    query = "",
    path,
    viewport = { width: 1440, height: 960 },
    mobile = false,
    steps = 0,
    scratch = false,
    generate = true,
    layer,
    head,
  },
) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1, isMobile: mobile, hasTouch: mobile });
  await page.goto(base + query);
  await page.waitForTimeout(2500);
  if (scratch) {
    await page.click("#rebuild");
    await page.waitForTimeout(800);
  }
  if (steps) {
    await page.evaluate((n) => window.tensoria.trainSteps(n), steps);
    await waitForStep(page, steps);
    await page.waitForTimeout(1500);
  }
  if (layer !== undefined) {
    await page.selectOption("#layer", String(layer));
    await page.selectOption("#head", String(head));
    await page.waitForTimeout(500);
  }
  if (generate) {
    await page.click("#generate");
    await page.waitForTimeout(3000);
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(300);
  await page.screenshot({ path, fullPage: !mobile });
  console.log("wrote", path);
  await page.close();
}

try {
  await waitForServer();
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH ?? "/usr/bin/google-chrome" });
  await capture(browser, { query: "?corpus=stories", path: "docs/stories.png" });
  await capture(browser, { query: "?corpus=stories", path: "docs/training-curve.png", scratch: true, steps: 2000 });
  await capture(browser, { query: "?corpus=code", path: "docs/code.png", layer: 1, head: 2 });
  await capture(browser, { query: "?corpus=names&lang=zh", path: "docs/names-zh.png" });
  await capture(browser, {
    query: "?corpus=stories",
    path: "docs/mobile.png",
    viewport: { width: 390, height: 844 },
    mobile: true,
  });
  await browser.close();
} finally {
  try {
    process.kill(-server.pid);
  } catch {
    /* already exited */
  }
}
