const C='vp-v15',F=['./','index.html','gate.js','app.bin','vendor/stretch/signalsmith-stretch.js','vendor/mp3/encoder.js','vendor/mp3/mp3.wasm','ai/worker.js','ai/separate.js','ai/models.json','manifest.json','icon-192.png','icon-512.png'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(F.map(u=>new Request(u,{cache:'reload'})))).then(()=>self.skipWaiting())));
// 只清舊版的 App 檔案；vp-model（AI 模型）要留著，不然每次更新都要重新下載
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>/^vp-v\d/.test(x)&&x!==C).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
const net=r=>fetch(r).then(s=>{if(s.ok&&!new URL(r.url).search){const cp=s.clone();caches.open(C).then(c=>c.put(r,cp))}return s});
// 加上這兩個標頭，AI 去人聲才能同時用好幾個 CPU 核心
const iso=s=>{if(!s||!s.body||s.type==='opaque')return s;const h=new Headers(s.headers);h.set('Cross-Origin-Opener-Policy','same-origin');h.set('Cross-Origin-Embedder-Policy','credentialless');return new Response(s.body,{status:s.status,statusText:s.statusText,headers:h})};
// vendor/ 和 ai/ort/ 裡的大檔案不會變：有存過就直接用，不重複下載。別的網站的檔案不經手
// 登入頁（?login）不加標頭，不然 Google 的登入視窗傳不回來
self.addEventListener('fetch',e=>{const r=e.request,u=new URL(r.url);if(r.method!=='GET'||u.origin!==location.origin)return;const p=(/\/(vendor|ai\/ort)\//.test(r.url)?caches.match(r).then(m=>m||net(r)):net(r).catch(()=>caches.match(r,{ignoreSearch:r.mode==='navigate'})));e.respondWith(r.mode==='navigate'&&u.searchParams.has('login')?p:p.then(iso))});
