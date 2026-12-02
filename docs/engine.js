/* In-browser inference for the Game of Life models (no dependencies).
   Mirrors life/models.py (ConvNet) and life/transformer.py (cell-token transformer). */
(function (root) {
  "use strict";

  function decode(b64) {
    var bin = (typeof atob === "function") ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    var u8 = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }

  function trueStep(b, S) {
    var out = new Uint8Array(S * S);
    for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) {
      var n = 0;
      for (var dy = -1; dy <= 1; dy++) for (var dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        n += b[((y + dy + S) % S) * S + ((x + dx + S) % S)];
      }
      var v = b[y * S + x];
      out[y * S + x] = (n === 3 || (v === 1 && n === 2)) ? 1 : 0;
    }
    return out;
  }

  function prepare(spec) {
    if (spec.type === "conv") {
      return { type: "conv", layers: spec.layers.map(function (L) {
        return { kind: L.kind, out: L.out, inp: L.inp, relu: L.relu, w: decode(L.w), b: decode(L.b) };
      }) };
    }
    var m = { type: "transformer", d: spec.d, heads: spec.heads, ff: spec.ff, pos: spec.pos,
      embed_w: decode(spec.embed_w), embed_b: decode(spec.embed_b),
      out_w: decode(spec.out_w), out_b: decode(spec.out_b), layers: [], peCache: {} };
    spec.layers.forEach(function (L) {
      var o = {}; Object.keys(L).forEach(function (k) { o[k] = decode(L[k]); }); m.layers.push(o);
    });
    return m;
  }

  function convForward(m, b, S) {
    var N = S * S, act = Float32Array.from(b), C = 1;
    m.layers.forEach(function (L) {
      var out = new Float32Array(L.out * N);
      if (L.kind === "conv3") {
        for (var o = 0; o < L.out; o++) for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) {
          var s = L.b[o];
          for (var c = 0; c < C; c++) for (var ky = 0; ky < 3; ky++) for (var kx = 0; kx < 3; kx++) {
            s += L.w[((o * C + c) * 3 + ky) * 3 + kx] * act[c * N + ((y + ky - 1 + S) % S) * S + ((x + kx - 1 + S) % S)];
          }
          out[o * N + y * S + x] = (L.relu && s < 0) ? 0 : s;
        }
      } else {
        for (var o2 = 0; o2 < L.out; o2++) for (var i = 0; i < N; i++) {
          var s2 = L.b[o2];
          for (var c2 = 0; c2 < C; c2++) s2 += L.w[o2 * C + c2] * act[c2 * N + i];
          out[o2 * N + i] = (L.relu && s2 < 0) ? 0 : s2;
        }
      }
      act = out; C = L.out;
    });
    return act;
  }

  function sincos(S, d) {
    var q = d / 4, pe = new Float32Array(S * S * d), f = [];
    for (var i = 0; i < q; i++) f.push(Math.exp(-Math.log(10000) * i / q));
    for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) {
      var base = (y * S + x) * d;
      for (var j = 0; j < q; j++) {
        pe[base + j] = Math.sin(y * f[j]); pe[base + q + j] = Math.cos(y * f[j]);
        pe[base + 2 * q + j] = Math.sin(x * f[j]); pe[base + 3 * q + j] = Math.cos(x * f[j]);
      }
    }
    return pe;
  }

  function layerNorm(x, T, d, w, b) {
    var out = new Float32Array(T * d);
    for (var t = 0; t < T; t++) {
      var mean = 0, v = 0, o = t * d;
      for (var c = 0; c < d; c++) mean += x[o + c];
      mean /= d;
      for (var c2 = 0; c2 < d; c2++) { var z = x[o + c2] - mean; v += z * z; }
      var inv = 1 / Math.sqrt(v / d + 1e-5);
      for (var c3 = 0; c3 < d; c3++) out[o + c3] = (x[o + c3] - mean) * inv * w[c3] + b[c3];
    }
    return out;
  }

  function linear(x, W, b, T, din, dout) {
    var out = new Float32Array(T * dout);
    for (var t = 0; t < T; t++) for (var o = 0; o < dout; o++) {
      var s = b[o], xo = t * din, wo = o * din;
      for (var i = 0; i < din; i++) s += W[wo + i] * x[xo + i];
      out[t * dout + o] = s;
    }
    return out;
  }

  function tfForward(m, b, S) {
    var T = S * S, d = m.d, H = m.heads, dh = d / H, scale = 1 / Math.sqrt(dh);
    var pe = null;
    if (m.pos === "sin") { if (!m.peCache[S]) m.peCache[S] = sincos(S, d); pe = m.peCache[S]; }
    var x = new Float32Array(T * d);
    for (var t = 0; t < T; t++) for (var c = 0; c < d; c++)
      x[t * d + c] = m.embed_w[c] * b[t] + m.embed_b[c] + (pe ? pe[t * d + c] : 0);
    m.layers.forEach(function (L) {
      var h = layerNorm(x, T, d, L.n1_w, L.n1_b);
      var qkv = linear(h, L.in_w, L.in_b, T, d, 3 * d);
      var att = new Float32Array(T * d), sc = new Float32Array(T);
      for (var hh = 0; hh < H; hh++) for (var i = 0; i < T; i++) {
        var mx = -Infinity, qo = i * 3 * d + hh * dh;
        for (var j = 0; j < T; j++) {
          var ko = j * 3 * d + d + hh * dh, s = 0;
          for (var cc = 0; cc < dh; cc++) s += qkv[qo + cc] * qkv[ko + cc];
          s *= scale; sc[j] = s; if (s > mx) mx = s;
        }
        var z = 0;
        for (var j2 = 0; j2 < T; j2++) { sc[j2] = Math.exp(sc[j2] - mx); z += sc[j2]; }
        for (var c4 = 0; c4 < dh; c4++) {
          var acc = 0;
          for (var j3 = 0; j3 < T; j3++) acc += sc[j3] * qkv[j3 * 3 * d + 2 * d + hh * dh + c4];
          att[i * d + hh * dh + c4] = acc / z;
        }
      }
      var o = linear(att, L.out_w, L.out_b, T, d, d);
      for (var k = 0; k < x.length; k++) x[k] += o[k];
      var h2 = layerNorm(x, T, d, L.n2_w, L.n2_b);
      var f1 = linear(h2, L.l1_w, L.l1_b, T, d, m.ff);
      for (var k2 = 0; k2 < f1.length; k2++) if (f1[k2] < 0) f1[k2] = 0;
      var f2 = linear(f1, L.l2_w, L.l2_b, T, m.ff, d);
      for (var k3 = 0; k3 < x.length; k3++) x[k3] += f2[k3];
    });
    var logits = new Float32Array(T);
    for (var t2 = 0; t2 < T; t2++) {
      var s3 = m.out_b[0];
      for (var c5 = 0; c5 < d; c5++) s3 += m.out_w[c5] * x[t2 * d + c5];
      logits[t2] = s3;
    }
    return logits;
  }

  function logits(m, b, S) { return m.type === "conv" ? convForward(m, b, S) : tfForward(m, b, S); }
  function predict(m, b, S) {
    var l = logits(m, b, S), out = new Uint8Array(S * S);
    for (var i = 0; i < out.length; i++) out[i] = l[i] > 0 ? 1 : 0;
    return out;
  }

  var api = { decode: decode, trueStep: trueStep, prepare: prepare, logits: logits, predict: predict };
  root.LifeEngine = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
