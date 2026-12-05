/* Render tex/notes/fb_guide.html (built by fb_guide_page.py) in a real browser: no page errors or failed requests, no failed or leftover math, no unfilled placeholders, no horizontal scroll, every figure loaded,
   both widgets answer; save screenshots (the training widget at its last step, for both starts). --disable-gpu: headless Chromium hangs on this machine without it.
   Usage: node fb_guide_page_check.cjs http://127.0.0.1:8095/practice-docs/notes/fb_guide.html <directory for screenshots> */
const { chromium } = require('/var/tmp/jbauer/vscode-jupyter-build/node_modules/playwright');
const assert = require('node:assert/strict'); const fs = require('node:fs');
const target = process.argv[2].startsWith('http') ? process.argv[2] : 'file://' + process.argv[2], out = process.argv[3];
(async () => {
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ executablePath: '/var/tmp/jbauer/ms-playwright/chromium-1148/chrome-linux/chrome', headless: true, args: ['--no-sandbox', '--disable-gpu'] });
  for (const [name, viewport, scheme] of [['desktop', { width: 1280, height: 900 }, 'light'], ['dark', { width: 1280, height: 900 }, 'dark'], ['phone', { width: 390, height: 844 }, 'light']]) {
    const page = await browser.newPage({ viewport, colorScheme: scheme }); const problems = [];
    page.on('pageerror', e => problems.push('pageerror ' + e)); page.on('requestfailed', r => problems.push('failed ' + r.url())); page.on('response', r => { if (r.status() >= 400 && !r.url().endsWith('/favicon.ico')) problems.push(r.status() + ' ' + r.url()); });
    await page.goto(target); await page.waitForTimeout(500);
    const r = await page.evaluate(() => { const text = document.querySelector('article').innerText.replace(/\s+/g, ' ');
      return { katexErrors: document.querySelectorAll('.katex-error').length, katex: document.querySelectorAll('.katex').length, rawMath: ['\\(', '\\[', '$$', '{{'].filter(t => text.includes(t)),
        images: [...document.images].map(i => [i.getAttribute('src'), i.naturalWidth]), overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth, words: text.split(' ').length, height: document.documentElement.scrollHeight }; });
    await page.click('#rwTwo'); const two = await page.textContent('#rwRead'); await page.fill('#rwD', '8'); await page.dispatchEvent('#rwD', 'input'); const eight = await page.textContent('#rwRead'); await page.click('#rwOne'); await page.fill('#rwD', '2'); await page.dispatchEvent('#rwD', 'input');
    const last = await page.getAttribute('#rlK', 'max'); await page.fill('#rlK', last); await page.dispatchEvent('#rlK', 'input'); const learned = await page.textContent('#rlRead');
    if (name === 'desktop') await page.locator('#learnBlock').screenshot({ path: out + '/learn_fresh.png' });
    await page.click('#rlAlias'); const alias = await page.textContent('#rlRead'); if (name === 'desktop') await page.locator('#learnBlock').screenshot({ path: out + '/learn_alias.png' });
    await page.click('#rlFresh'); await page.fill('#rlK', '0'); await page.dispatchEvent('#rlK', 'input'); const start = await page.textContent('#rlRead');
    console.log(name, JSON.stringify(r), '|', two, '|', eight, '|', start, '|', learned, '|', alias, '|', JSON.stringify(problems));
    assert.equal(r.katexErrors, 0); assert.deepEqual(r.rawMath, []); assert(r.images.every(i => i[1] > 0)); assert.equal(problems.length, 0); assert(r.overflow <= 0, 'horizontal scroll ' + r.overflow);
    await page.screenshot({ path: out + '/' + name + '.png', fullPage: true });
    if (name === 'desktop') { let k = 0; for (const h of await page.locator('section, header').all()) await h.screenshot({ path: out + '/section' + (k++) + '.png' }); }
    await page.close();
  }
  await browser.close();
})();
