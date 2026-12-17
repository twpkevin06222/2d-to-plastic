/** The editable segment mask: one byte per photo pixel, 1 = object. */
export interface Mask { data: Uint8Array; w: number; h: number }

/** Paint (1) or erase (0) with a round brush of radius `r` along (x0, y0) - (x1, y1).
 * Returns the touched rectangle [x0, y0, x1, y1] (inclusive), for a partial redraw. */
export function stroke(
  m: Mask, x0: number, y0: number, x1: number, y1: number, r: number, value: 0 | 1,
): [number, number, number, number] {
  const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / Math.max(r / 2, 0.5)))
  for (let i = 0; i <= steps; i++) dab(m, x0 + ((x1 - x0) * i) / steps, y0 + ((y1 - y0) * i) / steps, r, value)
  const c = (v: number, max: number) => Math.min(Math.max(Math.round(v), 0), max)
  return [
    c(Math.min(x0, x1) - r - 1, m.w - 1), c(Math.min(y0, y1) - r - 1, m.h - 1),
    c(Math.max(x0, x1) + r + 1, m.w - 1), c(Math.max(y0, y1) + r + 1, m.h - 1),
  ]
}

function dab(m: Mask, cx: number, cy: number, r: number, value: 0 | 1) {
  for (let y = Math.max(0, Math.ceil(cy - r)); y <= Math.min(m.h - 1, Math.floor(cy + r)); y++) {
    const half = Math.sqrt(Math.max(0, r * r - (y - cy) ** 2))
    const xa = Math.max(0, Math.ceil(cx - half))
    const xb = Math.min(m.w - 1, Math.floor(cx + half))
    if (xa <= xb) m.data.fill(value, y * m.w + xa, y * m.w + xb + 1)
  }
}

/** Grow (px > 0) or shrink (px < 0) the outline by |px| pixels, as a round brush would
 * (exact Euclidean distance). The photo's border does not count as background. */
export function growShrink(m: Mask, px: number): Mask {
  const out = new Uint8Array(m.data.length)
  const grow = px > 0
  const d = sqDistanceTo(m, grow ? 1 : 0)
  const r2 = px * px
  for (let i = 0; i < out.length; i++) out[i] = grow ? +(d[i] <= r2) : +(m.data[i] === 1 && d[i] > r2)
  return { ...m, data: out }
}

/** Squared distance from every pixel to the nearest pixel whose value is `site`
 * (Felzenszwalb & Huttenlocher's separable transform). */
function sqDistanceTo(m: Mask, site: number): Float64Array {
  const { w, h } = m
  const f = new Float64Array(w * h)
  for (let i = 0; i < f.length; i++) f[i] = m.data[i] === site ? 0 : 1e20
  const n = Math.max(w, h)
  const line = new Float64Array(n)
  const out = new Float64Array(n)
  const v = new Int32Array(n)
  const z = new Float64Array(n + 1)
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) line[y] = f[y * w + x]
    edt1d(line, h, out, v, z)
    for (let y = 0; y < h; y++) f[y * w + x] = out[y]
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) line[x] = f[y * w + x]
    edt1d(line, w, out, v, z)
    for (let x = 0; x < w; x++) f[y * w + x] = out[x]
  }
  return f
}

function edt1d(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array) {
  const meet = (q: number, p: number) => (f[q] + q * q - (f[p] + p * p)) / (2 * q - 2 * p)
  let k = 0
  v[0] = 0
  z[0] = -Infinity
  z[1] = Infinity
  for (let q = 1; q < n; q++) {
    let s = meet(q, v[k])
    while (s <= z[k]) s = meet(q, v[--k])
    v[++k] = q
    z[k] = s
    z[k + 1] = Infinity
  }
  k = 0
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++
    d[q] = (q - v[k]) ** 2 + f[v[k]]
  }
}

/** Browser only: the server's mask PNG (white = object) as a Mask. */
export async function decodeMask(png: Blob): Promise<Mask> {
  const bmp = await createImageBitmap(png)
  const c = document.createElement('canvas')
  c.width = bmp.width
  c.height = bmp.height
  const g = c.getContext('2d', { willReadFrequently: true })!
  g.drawImage(bmp, 0, 0)
  const px = g.getImageData(0, 0, c.width, c.height).data
  const data = new Uint8Array(c.width * c.height)
  for (let i = 0; i < data.length; i++) data[i] = +(px[i * 4] > 127)
  return { data, w: c.width, h: c.height }
}

/** Browser only: a Mask as a white-on-black PNG, what /api/segment/apply-mask reads. */
export function encodeMask(m: Mask): Promise<Blob> {
  const c = document.createElement('canvas')
  c.width = m.w
  c.height = m.h
  const img = new ImageData(m.w, m.h)
  for (let i = 0; i < m.data.length; i++) {
    const v = m.data[i] * 255
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v
    img.data[i * 4 + 3] = 255
  }
  c.getContext('2d')!.putImageData(img, 0, 0)
  return new Promise((ok, fail) => c.toBlob((b) => (b ? ok(b) : fail(new Error('PNG encoding failed'))), 'image/png'))
}
