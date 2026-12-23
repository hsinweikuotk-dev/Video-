// 在手機上執行 AI 去人聲。歌曲不會離開這台裝置，只會下載模型。
import * as ort from './ort/ort.webgpu.bundle.min.mjs';
import { separate, NETS } from './separate.js';

ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
const PART = 16 << 20, CACHE = 'vp-model';
const post = (m, t) => self.postMessage(m, t || []);

async function sha(buf) { return [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join(''); }

// 模型分成 16MB 一塊下載，每塊核對後才存起來；中途斷線，下次從斷掉的那塊接著下載
async function fetchModel(m) {
  const cache = await caches.open(CACHE), out = new Uint8Array(m.size);
  for (let i = 0; i < m.parts.length; i++) {
    const from = i * PART, to = Math.min(m.size, from + PART), key = m.url + '?part=' + i;
    const hit = await cache.match(key);
    let buf = hit && (await hit.arrayBuffer());
    if (!buf || buf.byteLength !== to - from) {
      for (let tries = 0; ; tries++) {
        try {
          const r = await fetch(m.url, { headers: { Range: `bytes=${from}-${to - 1}` } });
          if (r.status !== 206) throw new Error('HTTP ' + r.status);
          buf = await r.arrayBuffer();
          if (buf.byteLength !== to - from || (await sha(buf)) !== m.parts[i]) throw new Error('檔案不完整');
          break;
        } catch (e) { if (tries >= 3) throw Object.assign(new Error('模型下載中斷：' + e.message), { code: 'net' }); await new Promise((r) => setTimeout(r, 1500 * (tries + 1))); }
      }
      await cache.put(key, new Response(buf));
    }
    out.set(new Uint8Array(buf), from);
    post({ stage: 'download', p: to / m.size, mb: Math.round(m.size / 1e6) });
  }
  return out;
}

// onnxruntime-web 不會回報 GPU 錯誤（例如記憶體不足），要自己攔
async function guarded(fn) {
  const dev = await ort.env.webgpu.device;
  if (!dev) return fn();
  const kinds = ['validation', 'out-of-memory', 'internal'];
  kinds.forEach((k) => dev.pushErrorScope(k));
  let v, err, thrown;
  try { v = await fn(); } catch (e) { thrown = e; }
  for (const k of kinds.slice().reverse()) { const e = await dev.popErrorScope().catch(() => null); if (e && !err) err = new Error('GPU ' + k + ': ' + e.message); }
  if (thrown || err) throw thrown || err;
  return v;
}

async function open(tier, models) {
  const base = new URL('./', import.meta.url);
  if (tier === 'lite') {
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const bytes = await fetchModel(models.lite);
    post({ stage: 'load' });
    const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return { net: NETS.scnet, run: async (z, d) => (await s.run({ mix_spec: new ort.Tensor('float32', z, d) })).stems_spec.data };
  }
  const gpu = navigator.gpu && (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }));
  if (!gpu) throw Object.assign(new Error('這台裝置沒有可用的 GPU 運算'), { code: 'nogpu' });
  const m = gpu.features.has('shader-f16') ? models.f16 : models.f32;
  const graph = new Uint8Array(await (await fetch(new URL(m.graph, base))).arrayBuffer());
  const data = await fetchModel(m);
  post({ stage: 'load' });
  // 權重直接從下載的檔案搬進 GPU，不在記憶體裡多複製一份
  const s = await ort.InferenceSession.create(graph, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', externalData: [{ path: 'weights', data }] });
  if (m === models.f32) return { net: NETS.mel, run: (z, d) => guarded(async () => (await s.run({ mix_spec: new ort.Tensor('float32', z, d) })).stems_spec.data) };
  return {
    net: NETS.mel,
    run: (z, d) => guarded(async () => {
      const P = d[2] * d[3], D = [1, 2, d[2], d[3]], re = new Float32Array(2 * P), im = new Float32Array(2 * P), w = new Float32Array(4 * P);
      for (let c = 0; c < 2; c++) { re.set(z.subarray(2 * c * P, (2 * c + 1) * P), c * P); im.set(z.subarray((2 * c + 1) * P, (2 * c + 2) * P), c * P); }
      const o = await s.run({ spec_real: new ort.Tensor('float32', re, D), spec_imag: new ort.Tensor('float32', im, D) });
      for (let c = 0; c < 2; c++) { w.set(o.out_spec_real.data.subarray(c * P, (c + 1) * P), 2 * c * P); w.set(o.out_spec_imag.data.subarray(c * P, (c + 1) * P), (2 * c + 1) * P); }
      return w;
    }),
  };
}

self.onmessage = async ({ data: { chs, tier, from } }) => {
  try {
    const models = await (await fetch(new URL('./models.json', import.meta.url))).json();
    const { net, run } = await open(tier, models);
    // 算出來的東西不合理（GPU 出錯時會這樣）就當作失敗，不要交出壞掉的伴奏
    const checked = async (z, d) => {
      const o = await run(z, d);
      let a = 0, b = 0;
      for (let i = 0; i < z.length; i += 7) { a += z[i] * z[i]; const v = o[net.vocal * z.length + i]; b += v * v; }
      if (!Number.isFinite(b) || b > 4 * a + 1e-3) throw new Error('計算結果不正常');
      return o;
    };
    await separate(chs, net, checked, {
      from,
      onPiece: (k, l, r) => post({ piece: k, l, r }, [l.buffer, r.buffer]),
      onProgress: (i, n) => post({ stage: 'run', i, n }),
    });
    post({ done: true });
  } catch (e) { post({ error: String((e && e.message) || e), code: e && e.code }); }
};
