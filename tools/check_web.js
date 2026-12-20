// Open the browser demo, generate some text, and check that every view
// was drawn. Used by the pages workflow. Usage: node tools/check_web.js URL
const { chromium } = require("playwright");

(async () => {
  const url = process.argv[2];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1100, height: 1400 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  await page.waitForSelector("#controls:not([hidden])", { timeout: 120000 });
  await page.fill("#temp", "0");
  await page.fill("#maxn", "30");
  await page.click("#go");
  await page.waitForFunction(() => !document.querySelector("#go").disabled,
                             null, { timeout: 120000 });
  const tokens = await page.locator(".tok").count();
  const text = await page.textContent("#text");
  const stats = await page.textContent("#stats");
  const guesses = await page.locator("#guesses .g").count();
  console.log("text:", text);
  console.log("stats:", stats);
  await page.screenshot({ path: "web-demo.png", fullPage: true });
  await browser.close();
  if (errors.length || tokens < 10 || guesses !== 10) {
    console.log("FAIL", { errors, tokens, guesses });
    process.exit(1);
  }
  console.log(`PASS: ${tokens} tokens, ${guesses} guesses shown`);
})();
