// Capture hero.html to PNG frames: node hero.mjs PAGE_DIR OUT_DIR   (PAGE_DIR holds hero.html and frames/)
// then: ffmpeg -framerate 10 -i OUT_DIR/%04d.png -vf "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none" hero.gif
import {chromium} from 'playwright-core';
const [dir, out] = process.argv.slice(2), FPS = 10, SECONDS = 9.6;
const browser = await chromium.launch({channel: 'chrome', args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--allow-file-access-from-files']});
const page = await browser.newPage({viewport: {width: 1200, height: 560}});
await page.goto(`file://${dir}/hero.html`);
await page.evaluate(() => window.ready);
for (let i = 0; i < FPS * SECONDS; i++) {
  await page.evaluate(async t => { seek(t); await document.getElementById('p').decode(); }, (i / FPS + 5) % SECONDS);     // opens on the finished state, so a still shows the result
  await page.screenshot({path: `${out}/${String(i).padStart(4, '0')}.png`});
}
await browser.close();
