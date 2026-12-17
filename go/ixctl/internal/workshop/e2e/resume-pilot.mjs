import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {resolve, sep} from 'node:path';
import {chromium} from 'playwright';

// Offline-browser smoke for an exported Forge folder; the server and browser are disposable.
const root = resolve(process.argv[2]);
const mime = {html:'text/html',js:'text/javascript',css:'text/css',json:'application/json',webmanifest:'application/manifest+json',png:'image/png'};
const paths = [];
const entry = process.env.FORGE_ENTRY || '/';
const candidate = '67408f52496cc6274d8b4b79d2c2ee1307581b63';
const server = createServer(async (req,res)=>{
  const url = new URL(req.url,'http://localhost'), file = resolve(root, '.' + url.pathname + (url.pathname.endsWith('/') ? 'index.html' : ''));
  if (!file.startsWith(root + sep)) {res.writeHead(404).end();return;}
  paths.push(url.pathname);
  try {
    let bytes = await readFile(file);
    if (file.endsWith('/index.html')) {
      const fixture = url.searchParams.get('receipt-fixture');
      if (fixture === 'changed') bytes = bytes.toString().replace(
        'data-current-head="' + candidate + '"',
        'data-current-head="5fa9e48f674da53210b193b44e9eb56164210bf0"');
      if (fixture === 'unknown') bytes = bytes.toString().replace('data-current-head="' + candidate + '"', '');
    }
    res.writeHead(200,{'Content-Type':mime[file.split('.').at(-1)] || 'application/octet-stream'}).end(bytes);
  } catch { res.writeHead(404).end(); }
});
await new Promise(done=>server.listen(0,'127.0.0.1',done));
const origin = 'http://127.0.0.1:'+server.address().port;
let browser;
try {
  browser=await chromium.launch({executablePath:process.env.CHROMIUM || '/usr/bin/chromium',headless:true});
  const page=await browser.newPage({viewport:{width:360,height:800},isMobile:true,hasTouch:true,deviceScaleFactor:2});
  const external=[];
  await page.route('**/*',route=>{
    if(new URL(route.request().url()).origin!==origin){external.push(route.request().url());return route.abort();}
    return route.continue();
  });
  await page.goto(origin+entry);
  const panel=page.locator('#resume-pilot');
  await panel.waitFor({state:'attached',timeout:5000});
  assert.equal(await panel.isVisible(),false,'ordinary Forge hides the pilot');
  await page.goto(origin+entry+'?pilot=resume');
  await panel.waitFor({state:'visible',timeout:5000});
  assert.equal(await panel.evaluate(el=>el.open),false);
  await panel.locator('summary').first().click();
  assert.equal(await panel.evaluate(el=>el.open),true);
  const cards=await panel.locator('article').all();
  assert.equal(cards.length,3);
  for(const card of cards){
    const names=await card.locator(':scope > dl dt').allTextContents();
    assert.deepEqual(names,['Dernière preuve','Blocage','Prochaine action']);
    for(const url of await card.locator('a').evaluateAll(links=>links.map(a=>a.href)))
      assert.equal(new URL(url).origin,'https://github.com');
  }
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true,'360px fits without horizontal scrolling');
  const receipt = panel.locator('#claude-ga-623');
  await receipt.locator('summary').click({timeout:5000});
  const reviewed = receipt.locator('[data-receipt-status]');
  assert.equal((await reviewed.textContent()).trim(), 'Revue ciblée sur ce commit');
  assert.equal(await receipt.locator('[data-tested-commit]').getAttribute('href'),
    'https://github.com/GuitarAlchemist/ga/commit/' + candidate);
  assert.match(await receipt.innerText(), /501 réussis, 0 échec, 1 ignoré/);
  assert.match(await receipt.innerText(), /4 055 réussis, 0 échec, 11 ignorés/);
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true,'open receipt fits at 360px');
  if(process.env.FORGE_SCREENSHOT) await page.screenshot({path:process.env.FORGE_SCREENSHOT});
  for (const [fixture, message] of [
    ['changed', 'Revue à refaire'],
    ['unknown', 'Révision inconnue : revue non confirmée'],
  ]) {
    await page.goto(origin+entry+'?pilot=resume&receipt-fixture='+fixture);
    await panel.waitFor({state:'visible',timeout:5000});
    await panel.locator('summary').first().click();
    await receipt.locator('summary').click({timeout:5000});
    assert.equal((await reviewed.textContent()).trim(), message);
    assert.equal(await receipt.locator('[data-receipt-history]').isVisible(), true);
  }
  assert.deepEqual(external,[],'no outbound request');
  assert.ok(paths.every(p=>!p.includes('/api/')),'no Desktop API request');
  console.log('PASS 360px receipt: matching, changed, unknown head; ordinary Forge remains hidden; no outbound or Desktop API call');
} finally {
  await browser?.close();
  await new Promise(done=>server.close(done));
}
