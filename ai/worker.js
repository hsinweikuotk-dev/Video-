// 在手機上執行 AI 去人聲。歌曲不會離開這台裝置，只會下載模型。
import * as ort from './ort/ort.webgpu.bundle.min.mjs';
import { separate, NETS } from './separate.js';

ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
const PART = 16 << 20, CACHE = 'vp-model';
const post = (m, t) => self.postMessage(m, t || []);

async function sha(buf) { return [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join(''); }

// 模型分成 16MB 一塊下載，每塊核對後才存起來；中途斷線，下次從斷掉的那塊接著下載
async function fetchModel(m, quiet) {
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
    if (!quiet) post({ stage: 'download', p: to / m.size, mb: Math.round(m.size / 1e6) });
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
  if (tier === 'lite') {
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const bytes = await fetchModel(models.lite);
    post({ stage: 'load' });
    const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return { net: NETS.scnet, run: async (z, d) => (await s.run({ mix_spec: new ort.Tensor('float32', z, d) })).stems_spec.data };
  }
  const gpu = navigator.gpu && (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }));
  if (!gpu || !gpu.features.has('shader-f16')) throw Object.assign(new Error('這台裝置沒有可用的 GPU 運算'), { code: 'nogpu' });
  const graph = await fetchModel(models.graph, true);
  let data = await fetchModel(models.weights);
  post({ stage: 'load' });
  // simple：用過的 GPU 記憶體盡量重複使用，手機才裝得下
  const s = await guarded(() => ort.InferenceSession.create(graph, {
    executionProviders: [{ name: 'webgpu', storageBufferCacheMode: 'simple' }], graphOptimizationLevel: 'all',
    externalData: [{ path: 'duality_student_core_t1100.onnx.data', data }],
  }));
  data = null;
  return { net: NETS.mel, run: (z, [, , F, T]) => guarded(() => runMask(s, z, F, T)) };
}

// 這個模型吃 [1, 2F, T, 2]（頻率與左右聲道交錯），吐出同形狀的複數遮罩；人聲 = 頻譜 × 遮罩
async function runMask(s, z, F, T) {
  const P = F * T, x = new Float32Array(4 * P);
  for (let c = 0; c < 2; c++) for (let f = 0; f < F; f++) for (let t = 0; t < T; t++) {
    const k = 2 * c * P + f * T + t, j = ((2 * f + c) * T + t) * 2;
    x[j] = z[k]; x[j + 1] = z[k + P];
  }
  const { masks } = await s.run({ stft_repr: new ort.Tensor('float32', x, [1, 2 * F, T, 2]) });
  const m = masks.data, out = new Float32Array(4 * P);
  for (let c = 0; c < 2; c++) for (let f = 0; f < F; f++) for (let t = 0; t < T; t++) {
    const k = 2 * c * P + f * T + t, j = ((2 * f + c) * T + t) * 2;
    out[k] = z[k] * m[j] - z[k + P] * m[j + 1]; out[k + P] = z[k] * m[j + 1] + z[k + P] * m[j];
  }
  return out;
}

self.onmessage = async ({ data: { chs, tier, from } }) => {
  try {
    const models = await (await fetch(new URL('./models.json', import.meta.url))).json();
    const { net, run } = await open(tier, models);
    if (!from) post({ stage: 'probe' }); // 先試算一段
    await separate(chs, net, run, {
      from,
      onProbe: (ms, n) => post({ stage: 'run', i: 0, n, ms }),
      onPiece: (k, l, r) => post({ piece: k, l, r }, [l.buffer, r.buffer]),
      onProgress: (i, n) => post({ stage: 'run', i, n }),
    });
    post({ done: true });
  } catch (e) { post({ error: String((e && e.message) || e), code: e && e.code }); }
};
