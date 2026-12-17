import { useEffect, useMemo, useRef, useState } from 'react'
import { stroke, type Mask } from './maskops'
import { useStore, type Box } from './store'

const loadImage = (url: string) =>
  new Promise<HTMLImageElement>((ok, fail) => {
    const img = new Image()
    img.onload = () => ok(img)
    img.onerror = fail
    img.src = url
  })

/** Draw the mask's rectangle [x0, y0, x1, y1] (inclusive) onto `layer` in the accent colour
 * (made translucent when drawn). putImageData replaces pixels, so repeated strokes do not darken. */
function tint(layer: HTMLCanvasElement, m: Mask, [x0, y0, x1, y1]: number[]) {
  const w = x1 - x0 + 1
  const h = y1 - y0 + 1
  const img = new ImageData(w, h)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (m.data[(y0 + y) * m.w + x0 + x]) img.data.set([230, 60, 30, 255], (y * w + x) * 4)
  layer.getContext('2d')!.putImageData(img, x0, y0)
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
  const { image, seg, prompt, stale, set, maskEdit, maskTool, brushPx, maskOpacity, busy } = useStore()
  const { loadMask, snapshot, edited, undoMask, redoMask } = useStore()
  const canvas = useRef<HTMLCanvasElement>(null)
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [tick, setTick] = useState(0) // redraw after a brush stroke
  const [drag, setDrag] = useState<Box | null>(null)
  const [hover, setHover] = useState<[number, number] | null>(null) // canvas px, for the brush ring
  const painting = useRef<[number, number] | null>(null) // last stroke point, photo px
  const [size, setSize] = useState({ w: 0, h: 0 })
  const editing = !!maskEdit && maskTool !== 'view' && !busy
  // The mask, tinted, at photo size: rebuilt on whole-mask changes; brush strokes draw into it.
  const mask = useMemo(() => {
    if (!maskEdit) return null
    const c = document.createElement('canvas')
    c.width = maskEdit.w
    c.height = maskEdit.h
    tint(c, maskEdit, [0, 0, maskEdit.w - 1, maskEdit.h - 1])
    return c
  }, [maskEdit?.rev]) // eslint-disable-line react-hooks/exhaustive-deps -- rev marks whole-mask changes

  useEffect(() => {
    if (image) loadImage(image.url).then(setImg)
  }, [image])
  useEffect(() => {
    loadMask()
  }, [seg?.mask, loadMask])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement
      if (!(e.ctrlKey || e.metaKey) || typing) return
      const k = e.key.toLowerCase()
      if (k === 'y' || (k === 'z' && e.shiftKey)) redoMask()
      else if (k === 'z') undoMask()
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [undoMask, redoMask])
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
    if (mask && !stale[1]) {
      g.globalAlpha = maskOpacity
      g.drawImage(mask, ox, oy, w, h)
      g.globalAlpha = 1
    }
    const box = drag ?? (prompt.mode === 'box' ? prompt.box : null)
    if (box) {
      g.strokeStyle = '#fff'
      g.lineWidth = 2
      g.setLineDash([6, 4])
      g.strokeRect(ox + box[0] * fit, oy + box[1] * fit, (box[2] - box[0]) * fit, (box[3] - box[1]) * fit)
      g.setLineDash([])
    }
    if (editing && hover) {
      g.beginPath()
      g.arc(hover[0], hover[1], brushPx / 2, 0, 2 * Math.PI)
      g.lineWidth = 1.5
      g.strokeStyle = '#fff'
      g.stroke()
    }
    if (prompt.mode === 'points' && !editing)
      for (const [x, y, label] of prompt.points) {
        g.beginPath()
        g.arc(ox + x * fit, oy + y * fit, 7, 0, 2 * Math.PI)
        g.fillStyle = label ? '#1f9d55' : '#c8371e'
        g.fill()
        g.lineWidth = 2
        g.strokeStyle = '#fff'
        g.stroke()
      }
  }, [img, mask, size, fit, ox, oy, prompt, drag, stale, editing, hover, brushPx, maskOpacity, tick])

  const toCanvas = (e: React.PointerEvent): [number, number] => {
    const r = canvas.current!.getBoundingClientRect()
    return [e.clientX - r.left, e.clientY - r.top]
  }
  /** Photo px, unrounded, for smooth strokes. */
  const toPhoto = (e: React.PointerEvent): [number, number] => {
    const [cx, cy] = toCanvas(e)
    return [(cx - ox) / fit, (cy - oy) / fit]
  }
  const paint = (from: [number, number], to: [number, number]) => {
    const m = useStore.getState().maskEdit!
    const rect = stroke(m, from[0], from[1], to[0], to[1], brushPx / 2 / fit, maskTool === 'brush' ? 1 : 0)
    if (mask) tint(mask, m, rect)
    painting.current = to
    setTick((t) => t + 1)
  }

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
    <div className={`segment-view ${editing ? 'mode-paint' : `mode-${prompt.mode}`}`}>
      <canvas
        ref={canvas}
        style={{ width: size.w, height: size.h }}
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={(e) => {
          if (!img) return
          if (editing) {
            canvas.current!.setPointerCapture(e.pointerId)
            snapshot()
            edited()
            const p = toPhoto(e)
            paint(p, p)
            return
          }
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
          if (editing) setHover(toCanvas(e))
          if (editing && painting.current) paint(painting.current, toPhoto(e))
          else if (drag) setDrag([drag[0], drag[1], ...toImage(e)])
        }}
        onPointerLeave={() => setHover(null)}
        onPointerUp={() => {
          painting.current = null
          if (!drag) return
          const [x0, y0, x1, y1] = drag
          setDrag(null)
          if (Math.abs(x1 - x0) > 4 && Math.abs(y1 - y0) > 4)
            set({ prompt: { ...prompt, box: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)] } })
        }}
      />
      {editing && (
        <p className="overlay-hint">
          {maskTool === 'brush' ? 'Paint to add to the mask' : 'Paint to remove from the mask'} · Ctrl+Z undo · Ctrl+Y redo
        </p>
      )}
      {img && !editing && prompt.mode === 'points' && (
        <p className="overlay-hint">Left click: include · right click: exclude</p>
      )}
      {img && !editing && prompt.mode === 'box' && <p className="overlay-hint">Drag a box around the object</p>}
    </div>
  )
}
