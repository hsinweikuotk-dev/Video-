// AI 去人聲的核心：把立體聲切成一段一段，過模型得到人聲，再無縫接回去。
// 伴奏 = 原曲 − 人聲，所以伴奏裡不會有模型「編」出來的聲音，只可能有沒抓乾淨的殘留。
// 切段與淡入淡出的方式和 Music-Source-Separation-Training 的 demix() 一致（MIT, Roman Solovyev）。
// 這份檔案同時給 Web Worker 和 Node 測試使用。

export const RATE = 44100;

// spec：模型吃 [1, 4, F, T]（左實、左虛、右實、右虛），吐出 [1, 4×音軌數, F, T]
export const NETS = {
  mel: { n: 2048, hop: 441, window: 'hann', scale: 1, seg: 484658, T: 1100, vocal: 0, standardize: false },
  scnet: { n: 4096, hop: 1024, window: 'ones', scale: 1 / 64, seg: 485100, T: 476, vocal: 3, standardize: true },
};

// 就地計算的複數 FFT（正向）。反向時把實部和虛部對調再呼叫即可。
// n 可以是 2 的次方再乘上 3 或 5：先拆成 n = m × odd，做 odd 組長度 m 的 FFT，再合起來。
function makeFFT(n) {
  let m = 1;
  while (n % (m * 2) === 0) m *= 2;
  const odd = n / m, cos = new Float64Array(n), sin = new Float64Array(n), rev = new Uint32Array(m), bits = Math.log2(m);
  for (let i = 0; i < n; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = -Math.sin((2 * Math.PI * i) / n); }
  for (let i = 0; i < m; i++) { let r = 0; for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[i] = r; }
  const pow2 = (re, im) => {
    for (let i = 0; i < m; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let len = 2; len <= m; len <<= 1) {
      const h = len >> 1, st = n / len;
      for (let i = 0; i < m; i += len) for (let k = 0, w = 0; k < h; k++, w += st) {
        const a = i + k, b = a + h, xr = re[b] * cos[w] - im[b] * sin[w], xi = re[b] * sin[w] + im[b] * cos[w];
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
      }
    }
  };
  if (odd === 1) return pow2;
  const A = new Float64Array(n), B = new Float64Array(n), rows = Array.from({ length: odd }, (_, r) => [A.subarray(r * m, (r + 1) * m), B.subarray(r * m, (r + 1) * m)]);
  return (re, im) => {
    for (let r = 0; r < odd; r++) { const [a, b] = rows[r]; for (let i = 0, j = r; i < m; i++, j += odd) { a[i] = re[j]; b[i] = im[j]; } pow2(a, b); }
    for (let k = 0; k < n; k++) {
      let x = 0, y = 0;
      for (let r = 0, w = 0, q = k % m; r < odd; r++, w += k, q += m) { if (w >= n) w -= n; x += A[q] * cos[w] - B[q] * sin[w]; y += A[q] * sin[w] + B[q] * cos[w]; }
      re[k] = x; im[k] = y;
    }
  };
}

function reflect(i, n) {
  if (n === 1) return 0;
  const p = 2 * (n - 1);
  i = ((i % p) + p) % p;
  return i < n ? i : p - i;
}

export function makeSTFT({ n, hop, window, scale, T }) {
  const F = n / 2 + 1, fft = makeFFT(n), re = new Float64Array(n), im = new Float64Array(n), win = new Float64Array(n), P = F * T;
  for (let i = 0; i < n; i++) win[i] = window === 'ones' ? 1 : 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  const total = (T - 1) * hop + n, env = new Float64Array(total);
  for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) env[t * hop + i] += win[i] * win[i];
  return {
    F,
    // 左右聲道當成一個複數訊號的實部與虛部，一次 FFT 算兩個聲道
    forward(l, r, out) {
      const N = l.length;
      for (let t = 0; t < T; t++) {
        const p0 = t * hop - n / 2;
        for (let i = 0; i < n; i++) { const j = p0 + i, q = j >= 0 && j < N ? j : reflect(j, N); re[i] = l[q] * win[i]; im[i] = r[q] * win[i]; }
        fft(re, im);
        for (let f = 0; f < F; f++) {
          const g = (n - f) % n, k = f * T + t;
          out[k] = ((re[f] + re[g]) / 2) * scale; out[k + P] = ((im[f] - im[g]) / 2) * scale;
          out[k + 2 * P] = ((im[f] + im[g]) / 2) * scale; out[k + 3 * P] = ((re[g] - re[f]) / 2) * scale;
        }
      }
      return out;
    },
    inverse(z, base, len) {
      const L = new Float64Array(total), R = new Float64Array(total), s = 1 / (scale * n);
      for (let t = 0; t < T; t++) {
        for (let f = 0; f < F; f++) {
          const k = base + f * T + t, edge = f === 0 || f === n / 2;
          const a = z[k], b = edge ? 0 : z[k + P], c = z[k + 2 * P], d = edge ? 0 : z[k + 3 * P];
          re[f] = a - d; im[f] = b + c;
          if (!edge) { re[n - f] = a + d; im[n - f] = c - b; }
        }
        fft(im, re); // 對調 = 反向轉換
        const o = t * hop;
        for (let i = 0; i < n; i++) { L[o + i] += re[i] * win[i] * s; R[o + i] += im[i] * win[i] * s; }
      }
      const l = new Float32Array(len), r = new Float32Array(len), pad = n / 2;
      for (let i = 0; i < len && i + pad < total; i++) if (env[i + pad] > 1e-8) { l[i] = L[i + pad] / env[i + pad]; r[i] = R[i + pad] / env[i + pad]; }
      return [l, r];
    },
  };
}

// 每段前後各重疊一半。第 k 塊成品是 [k×步長, (k+1)×步長)，算完就交出去，可以中斷後接著做。
export function plan(N, net) {
  const L = net.seg, step = L / 2, border = N > 2 * step ? step : 0, M = N + 2 * border;
  const count = M <= L ? 1 : Math.ceil((M - L) / step) + 1;
  return { L, step, border, M, count };
}

const rms = (chs) => { let e = 0, n = 0; for (const c of chs) { for (let i = 0; i < c.length; i++) e += c[i] * c[i]; n += c.length; } return Math.sqrt(e / n); };

/**
 * chs：[左, 右]，44.1kHz。run(spec) 執行模型並回傳輸出陣列。
 * 幾乎沒聲音的段落（前奏、結尾留白）模型會亂猜，直接當作沒有人聲。
 * from：已經有幾塊成品（續做用）。onPiece(k, 左, 右) 收成品，位置見 plan()。
 */
export async function separate(chs, net, run, { from = 0, onPiece, onProgress, onProbe, cancelled } = {}) {
  const N = chs[0].length, { L, step, border, M, count } = plan(N, net), stft = makeSTFT(net), fade = Math.floor(L / 10);
  let mean = 0, sd = 1;
  if (net.standardize) {
    let v = 0;
    for (let i = 0; i < N; i++) mean += (chs[0][i] + chs[1][i]) / 2;
    mean /= N;
    for (let i = 0; i < N; i++) { const d = (chs[0][i] + chs[1][i]) / 2 - mean; v += d * d; }
    sd = Math.sqrt(v / N) || 1;
  }
  const at = (c, i) => { const j = i - border; return c[j >= 0 && j < N ? j : reflect(j, N)]; };
  const spec = new Float32Array(4 * stft.F * net.T), padLen = Math.max(L, (net.T - 1) * net.hop);
  const seg = [new Float32Array(padLen), new Float32Array(padLen)];
  // 讀第 k 段（原始音量）
  const load = (k) => {
    const start = k * step, len = Math.min(L, M - start), mirror = len > L / 2;
    for (let c = 0; c < 2; c++) {
      seg[c].fill(0);
      for (let i = 0; i < L; i++) seg[c][i] = i < len ? at(chs[c], start + i) : mirror ? at(chs[c], start + reflect(i, len)) : 0;
    }
    return len;
  };
  const whole = rms(chs);
  // 算出 seg 的人聲。大聲的段落結果不合理 = 裝置算錯，丟出錯誤；很小聲的段落不合理就當作沒有人聲
  const infer = async () => {
    const level = rms(seg);
    if (level < 1e-5 || level < whole * 1e-3) return null;
    const input = net.standardize ? seg.map((c) => { const o = new Float32Array(padLen); for (let i = 0; i < L; i++) o[i] = (c[i] - mean) / sd; return o; }) : seg;
    const z = await run(stft.forward(input[0], input[1], spec), [1, 4, stft.F, net.T]);
    const v = stft.inverse(z, net.vocal * 4 * stft.F * net.T, L), out = rms(v) * sd;
    if (!Number.isFinite(out)) throw new Error('計算結果不是數字');
    if (out > 2 * level) { if (level < whole * 0.1) return null; throw new Error('計算結果太大聲，' + (out / level).toFixed(1) + ' 倍'); }
    // 正確的人聲從原曲扣掉後只會變小聲；變大聲表示算出來的是雜訊
    let e = 0;
    for (let c = 0; c < 2; c++) for (let i = 0; i < L; i++) e += (seg[c][i] - v[c][i] * sd) ** 2;
    const rest = Math.sqrt(e / (2 * L));
    if (rest > 1.2 * level && level > whole * 0.1) throw new Error('計算結果是雜訊，' + (rest / level).toFixed(1) + ' 倍');
    return v;
  };
  // 先試算最大聲的一段：跑不動的裝置馬上就知道，也能先估時間
  if (onProbe && from === 0) {
    let best = 0, top = -1;
    for (let k = 0; k < count; k++) { let e = 0; for (let i = Math.max(0, k * step - border), n = Math.min(N, k * step - border + L); i < n; i += 32) e += chs[0][i] ** 2 + chs[1][i] ** 2; if (e > top) { top = e; best = k; } }
    load(best);
    const t = Date.now(), v = await infer();
    if (v && rms(v) === 0) throw new Error('計算結果全是空的');
    onProbe(Date.now() - t, count);
  }
  let acc = [new Float64Array(L), new Float64Array(L)], ws = new Float64Array(L);
  for (let k = Math.max(0, from - 1); k < count; k++) {
    if (cancelled && cancelled()) return false;
    const len = load(k), v = await infer();
    for (let i = 0; i < len; i++) {
      let w = 1;
      if (k > 0 && i < fade) w = i / (fade - 1);
      if (k < count - 1 && i >= L - fade) w = Math.min(w, (L - 1 - i) / (fade - 1));
      ws[i] += w;
      if (v) { acc[0][i] += v[0][i] * w * sd; acc[1][i] += v[1][i] * w * sd; }
    }
    const last = k === count - 1, n = last ? L : step;
    if (k >= from) {
      const out = acc.map((a) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) if (ws[i] > 0) o[i] = a[i] / ws[i]; return o; });
      await onPiece(k, out[0], out[1]);
    }
    for (const a of [acc[0], acc[1], ws]) { a.copyWithin(0, step); a.fill(0, L - step); }
    if (onProgress) onProgress(k + 1, count);
  }
  return true;
}

// 把所有成品接成和原曲一樣長的人聲
export function join(pieces, N, net) {
  const { step, border } = plan(N, net), out = [new Float32Array(N), new Float32Array(N)];
  pieces.forEach((p, k) => {
    for (let c = 0; c < 2; c++) for (let i = 0, d = k * step - border; i < p[c].length; i++, d++) if (d >= 0 && d < N) out[c][d] = p[c][i];
  });
  return out;
}
