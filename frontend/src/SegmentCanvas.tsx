import { useEffect, useRef, useState } from 'react'
import { useStore, type Box } from './store'

const loadImage = (url: string) =>
  new Promise<HTMLImageElement>((ok, fail) => {
    const img = new Image()
    img.onload = () => ok(img)
    img.onerror = fail
    img.src = url
  })

/** The binary mask as a translucent accent-coloured layer. */
async function tintedMask(url: string): Promise<HTMLCanvasElement> {
  const img = await loadImage(url)
  const c = document.createElement('canvas')
  c.width = img.naturalWidth
  c.height = img.naturalHeight
  const g = c.getContext('2d')!
  g.drawImage(img, 0, 0)
  const d = g.getImageData(0, 0, c.width, c.height)
  for (let i = 0; i < d.data.length; i += 4) {
    const on = d.data[i] > 127
    d.data[i] = 230
    d.data[i + 1] = 60
    d.data[i + 2] = 30
    d.data[i + 3] = on ? 120 : 0
  }
  g.putImageData(d, 0, 0)
  return c
}

export function Dropzone() {
  const setImage = useStore((s) => s.setImage)
  const [over, setOver] = useState(false)
  return (
    <label
      className={`dropzone ${over ? 'over' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        const f = e.dataTransfer.files[0]
        if (f) setImage(f)
      }}
    >
      <input
        id="image-file"
        type="file"
        accept="image/png,image/jpeg,image/webp"
        onChange={(e) => e.target.files?.[0] && setImage(e.target.files[0])}
      />
      <strong>Drop a photo here</strong>
      <span>or click to choose a PNG, JPEG or WebP</span>
    </label>
  )
}

export function SegmentCanvas() {
  const { image, seg, prompt, stale, set } = useStore()
  const canvas = useRef<HTMLCanvasElement>(null)
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [tinted, setTinted] = useState<{ url: string; canvas: HTMLCanvasElement } | null>(null)
  const mask = seg && tinted?.url === seg.mask.url ? tinted.canvas : null
  const [drag, setDrag] = useState<Box | null>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })

  useEffect(() => {
    if (image) loadImage(image.url).then(setImg)
  }, [image])
  useEffect(() => {
    if (seg) tintedMask(seg.mask.url).then((canvas) => setTinted({ url: seg.mask.url, canvas }))
  }, [seg])
  useEffect(() => {
    const el = canvas.current!.parentElement!
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // image px <-> canvas px
  const fit = img
    ? Math.min(size.w / img.naturalWidth, size.h / img.naturalHeight)
    : 1
  const ox = img ? (size.w - img.naturalWidth * fit) / 2 : 0
  const oy = img ? (size.h - img.naturalHeight * fit) / 2 : 0

  useEffect(() => {
    const c = canvas.current!
    const dpr = devicePixelRatio
    c.width = size.w * dpr
    c.height = size.h * dpr
    const g = c.getContext('2d')!
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    g.clearRect(0, 0, size.w, size.h)
    if (!img) return
    const w = img.naturalWidth * fit
    const h = img.naturalHeight * fit
    g.drawImage(img, ox, oy, w, h)
    if (mask && !stale[1]) g.drawImage(mask, ox, oy, w, h)
    const box = drag ?? (prompt.mode === 'box' ? prompt.box : null)
    if (box) {
      g.strokeStyle = '#fff'
      g.lineWidth = 2
      g.setLineDash([6, 4])
      g.strokeRect(ox + box[0] * fit, oy + box[1] * fit, (box[2] - box[0]) * fit, (box[3] - box[1]) * fit)
      g.setLineDash([])
    }
    if (prompt.mode === 'points')
      for (const [x, y, label] of prompt.points) {
        g.beginPath()
        g.arc(ox + x * fit, oy + y * fit, 7, 0, 2 * Math.PI)
        g.fillStyle = label ? '#1f9d55' : '#c8371e'
        g.fill()
        g.lineWidth = 2
        g.strokeStyle = '#fff'
        g.stroke()
      }
  }, [img, mask, size, fit, ox, oy, prompt, drag, stale])

  const toImage = (e: React.PointerEvent | React.MouseEvent): [number, number] => {
    const r = canvas.current!.getBoundingClientRect()
    const x = (e.clientX - r.left - ox) / fit
    const y = (e.clientY - r.top - oy) / fit
    return [
      Math.round(Math.min(Math.max(x, 0), img!.naturalWidth - 1)),
      Math.round(Math.min(Math.max(y, 0), img!.naturalHeight - 1)),
    ]
  }

  return (
    <div className={`segment-view mode-${prompt.mode}`}>
      <canvas
        ref={canvas}
        style={{ width: size.w, height: size.h }}
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={(e) => {
          if (!img) return
          const [x, y] = toImage(e)
          if (prompt.mode === 'points') {
            const label = e.button === 2 ? 0 : 1
            set({ prompt: { ...prompt, points: [...prompt.points, [x, y, label]] } })
          } else if (prompt.mode === 'box') {
            canvas.current!.setPointerCapture(e.pointerId)
            setDrag([x, y, x, y])
          }
        }}
        onPointerMove={(e) => {
          if (drag) setDrag([drag[0], drag[1], ...toImage(e)])
        }}
        onPointerUp={() => {
          if (!drag) return
          const [x0, y0, x1, y1] = drag
          setDrag(null)
          if (Math.abs(x1 - x0) > 4 && Math.abs(y1 - y0) > 4)
            set({ prompt: { ...prompt, box: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)] } })
        }}
      />
      {img && prompt.mode === 'points' && (
        <p className="overlay-hint">Left click: include · right click: exclude</p>
      )}
      {img && prompt.mode === 'box' && <p className="overlay-hint">Drag a box around the object</p>}
    </div>
  )
}
