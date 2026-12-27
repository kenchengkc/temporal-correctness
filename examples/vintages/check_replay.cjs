// Optional browser regression test. With Playwright and its Chromium installed,
// run node examples/vintages/check_replay.cjs. CHROMIUM_EXECUTABLE overrides the binary.
const assert = require("node:assert/strict");
const { resolve } = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

const file = pathToFileURL(resolve(__dirname, "../../docs/replay.html")).href;

// Each entry is the original CSV row position visible at a publication boundary.
// A fixed oracle catches regressions in the generator as well as the replay.
const picks = [[0, 1, 2, 2, 2, 5], [0, 1, 2, 3, 4, 6]];
const percentages = ["−0.3%", "−0.2%", "−0.5%", "+3.0%", "+3.3%", "−0.6%", "+3.8%"];

async function check(browser, width) {
  const phone = width < 500;
  const page = await browser.newPage({
    viewport: { width, height: 844 },
    hasTouch: phone,
    isMobile: phone,
    timezoneId: phone ? "Asia/Shanghai" : "America/New_York",
    offline: true,
  });
  const issues = [];
  page.on("pageerror", err => issues.push(err.message));
  page.on("request", req => { if (req.url() !== file) issues.push(req.url()); });
  await page.goto(file);

  const press = element => phone ? element.tap() : element.click();
  const slider = page.locator("#clock-slider");
  async function expectRow(index, clock) {
    const visible = page.locator("#eligible");
    assert.equal(await visible.locator(".rate").innerText(), percentages[index] ?? "No match");
    assert.equal(await page.locator("#seconds").innerText(), clock + " UTC");
    assert.equal(await page.locator("#ledger .selected").evaluateAll(
      rows => rows[0]?.sectionRowIndex
    ), index);
    assert.equal(await visible.locator("a").isVisible(), index !== undefined);
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  }

  await expectRow(2, "12:30:00");
  for (const [q, order] of picks.entries()) {
    await press(page.locator(".choice").nth(q));
    assert.equal(await page.locator("#naive .rate").innerText(), percentages[order.at(-1)]);
    for (const [i, expected] of order.entries()) {
      await press(page.locator("#release-dates button").nth(i));
      await expectRow(expected, "12:30:00");
      await press(page.locator("#previous"));
      await expectRow(order[i - 1], "12:29:59");
      await press(page.locator("#next"));
      await expectRow(expected, "12:30:00");
    }
    await slider.press("ArrowLeft");
    await expectRow(order.at(-2), "12:29:59");
    await slider.press("Home");
    await expectRow(undefined, "12:30:00");
  }
  await press(page.locator("#open-sources"));
  assert.equal(await page.locator("#ledger a:visible").count(), 7);
  assert.deepEqual(issues, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });
  try {
    for (const width of [320, 390, 1440]) await check(browser, width);
    console.log("All release boundaries passed on three viewport sizes.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
