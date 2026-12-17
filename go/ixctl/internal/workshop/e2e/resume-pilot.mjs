import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createServer} from 'node:http';
import {resolve, sep} from 'node:path';
import {chromium} from 'playwright';

// Offline-browser smoke for an exported Forge folder; the server and browser are disposable.
const root = resolve(process.argv[2]);
const mime = {html:'text/html',js:'text/javascript',css:'text/css',json:'application/json',webmanifest:'application/manifest+json',png:'image/png'};
const paths = [];
const server = createServer(async (req,res)=>{
  const url = new URL(req.url,'http://localhost'), file = resolve(root, '.' + url.pathname + (url.pathname.endsWith('/') ? 'index.html' : ''));
  if (!file.startsWith(root + sep)) {res.writeHead(404).end();return;}
  paths.push(url.pathname);
  try {
    const bytes = await readFile(file);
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
  await page.goto(origin+'/');
  const panel=page.locator('#resume-pilot');
  await panel.waitFor({state:'attached',timeout:5000});
  assert.equal(await panel.isVisible(),false,'ordinary Forge hides the pilot');
  await page.goto(origin+'/?pilot=resume');
  await panel.waitFor({state:'visible',timeout:5000});
  assert.equal(await panel.evaluate(el=>el.open),false);
  await panel.locator('summary').click();
  assert.equal(await panel.evaluate(el=>el.open),true);
  const cards=await panel.locator('article').all();
  assert.equal(cards.length,3);
  for(const card of cards){
    const names=await card.locator('dt').allTextContents();
    assert.deepEqual(names,['Dernière preuve','Blocage','Prochaine action']);
    for(const url of await card.locator('a').evaluateAll(links=>links.map(a=>a.href)))
      assert.equal(new URL(url).origin,'https://github.com');
  }
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true,'360px fits without horizontal scrolling');
  assert.deepEqual(external,[],'no outbound request');
  assert.ok(paths.every(p=>!p.startsWith('/workshop/api/')),'no Desktop API request');
  if(process.env.FORGE_SCREENSHOT) await page.screenshot({path:process.env.FORGE_SCREENSHOT});
  console.log('PASS normal Forge unchanged, 360px pilot opens in one tap, three evidence cards, no network or Desktop API call');
} finally {
  await browser?.close();
  await new Promise(done=>server.close(done));
}
