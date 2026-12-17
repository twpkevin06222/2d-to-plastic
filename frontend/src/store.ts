import { create } from 'zustand'
import { api, ApiError, b64Blob, type PartInfo, type Report } from './api'
import { assignFilaments, BAMBU_PLA_BASIC, filamentSlots, MAX_FILAMENTS } from './filaments'
import { decodeMask, encodeMask, growShrink, type Mask } from './maskops'
import { complete, FRESH, type Stale, type Step } from './stale'

/** A pipeline artefact: its bytes, and an object URL for display (revoked when replaced). */
export interface Asset { blob: Blob; url: string }

const asset = (blob: Blob): Asset => ({ blob, url: URL.createObjectURL(blob) })
const drop = (...a: (Asset | null | undefined)[]) => {
  for (const x of a) if (x) URL.revokeObjectURL(x.url)
}

export type PromptMode = 'auto' | 'text' | 'points' | 'box'
export type MaskTool = 'view' | 'brush' | 'erase'
const UNDO_STEPS = 10

/** The segment mask being edited by hand. `rev` changes on every whole-mask change (load,
 * grow / shrink, undo) so the canvas redraws; brush strokes redraw the canvas directly. */
export interface MaskEdit extends Mask {
  undo: Uint8Array[]
  redo: Uint8Array[]
  dirty: boolean // differs from the mask the current cutout was made from
  rev: number
}
export type Point = [number, number, 0 | 1]
export type Box = [number, number, number, number]

export interface SegResult {
  cutout: Asset
  mask: Asset // the mask the cutout was made from
  modelMask: Asset // SAM 3's, before hand edits
  candidates: { asset: Asset; score: number }[]
  chosen: number
}

export interface Toast { id: number; message: string; code: string }

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31)

const runId = () => {
  const d = new Date()
  const p = (n: number) => String(n).padStart(2, '0')
  const stamp = `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`
  return `${stamp}_${Math.random().toString(16).slice(2, 6)}`
}

const initial = {
  step: 1 as Step,
  stale: FRESH as Stale,
  image: null as Asset | null,
  prompt: {
    mode: 'auto' as PromptMode,
    text: '',
    points: [] as Point[],
    box: null as Box | null,
    hardEdge: false,
  },
  seg: null as SegResult | null,
  maskEdit: null as MaskEdit | null,
  maskTool: 'view' as MaskTool,
  brushPx: 40, // on screen
  maskOpacity: 0.5,
  /** /api/segment/apply-mask options, besides the prompt's hard edge */
  maskOpts: { keep_largest: false, fill_small_holes: false, matte_edge: false },
  growPx: 10, // photo pixels
  genOpts: { resolution: 512 as 512 | 1024, steps: 50, guidance: 7, seed: randomSeed() },
  raw: null as Asset | null,
  rawMeta: null as Record<string, unknown> | null,
  prepOpts: {
    target_height_mm: 80,
    base_cut_mm: 0,
    nozzle_mm: 0.4,
    target_faces: 300_000,
    smooth_iterations: 0,
  },
  print: null as Asset | null,
  report: null as Report | null,
  nParts: null as number | null,
  tool: 'select' as 'select' | 'click',
  granularity: null as 'small' | 'medium' | 'large' | null,
  parts: null as Asset | null,
  partInfo: [] as PartInfo[],
  partsMeta: null as Record<string, unknown> | null,
  palette: BAMBU_PLA_BASIC.slice(0, 8),
  /** part key (its server colour) -> palette index */
  colorMap: {} as Record<string, number>,
  selected: [] as number[],
  hovered: null as number | null,
  fmt: 'bambu_3mf' as 'bambu_3mf' | '3mf' | 'stl',
  exportWarnings: [] as string[],
  saveOutputs: false,
  runId: runId(),
  runDir: null as string | null,
  busy: null as Step | null,
  progress: null as { pct: number; msg: string } | null,
  toasts: [] as Toast[],
}

type Data = typeof initial

export interface State extends Data {
  set: (patch: Partial<Data>) => void
  setImage: (file: Blob) => void
  setSeg: (seg: SegResult) => void
  setRaw: (glb: Blob, meta: Record<string, unknown>) => void
  setPrint: (glb: Blob, report: Report) => void
  setParts: (glb: Blob, parts: PartInfo[], meta: Record<string, unknown>) => void
  setPalette: (palette: string[]) => void
  assign: (partIds: number[], filament: number) => void
  toast: (message: string, code?: string) => void
  dismiss: (id: number) => void
  runSegment: (maskIndex?: number) => Promise<void>
  loadMask: () => Promise<void>
  snapshot: () => void
  edited: () => void
  undoMask: () => void
  redoMask: () => void
  resetMask: () => Promise<void>
  growMask: (px: number) => void
  applyMaskEdits: () => Promise<void>
  runGenerate: (newSeed?: boolean) => Promise<void>
  runPrep: () => Promise<void>
  runParts: (point?: [number, number, number]) => Promise<void>
  mergeSelected: () => Promise<void>
  runExport: () => Promise<{ blob: Blob; filename: string } | null>
}

let toastId = 0

export const useStore = create<State>()((set, get) => {
  /** Run a server step: one at a time in this client; errors become toasts. */
  const task = async <T>(step: Step, fn: () => Promise<T>): Promise<T | null> => {
    if (get().busy) return null
    set({ busy: step, progress: null })
    try {
      return await fn()
    } catch (e) {
      const err = e instanceof ApiError ? e : new ApiError(String(e), 'client_error')
      get().toast(err.message, err.code)
      return null
    } finally {
      set({ busy: null, progress: null })
    }
  }
  const saving = () => {
    const s = get()
    return s.saveOutputs ? { save_outputs: true, run_id: s.runId } : {}
  }
  const ranIn = (runDir: string | null) => {
    if (runDir) set({ runDir })
  }
  const onProgress = (p: { pct: number; msg: string }) =>
    set({ progress: { pct: p.pct, msg: p.msg } })

  return {
    ...initial,
    set: (patch) => set(patch),

    setImage: (file) => {
      const s = get()
      drop(s.image, s.raw, s.print, s.parts)
      if (s.seg) drop(s.seg.cutout, s.seg.mask, s.seg.modelMask, ...s.seg.candidates.map((c) => c.asset))
      set({
        ...initial,
        palette: s.palette,
        saveOutputs: s.saveOutputs,
        genOpts: { ...s.genOpts, seed: randomSeed() },
        prepOpts: s.prepOpts,
        brushPx: s.brushPx,
        maskOpacity: s.maskOpacity,
        maskOpts: s.maskOpts,
        growPx: s.growPx,
        fmt: s.fmt,
        toasts: s.toasts,
        runId: runId(),
        image: asset(file),
      })
    },

    setSeg: (seg) => {
      const old = get().seg
      if (old) drop(old.cutout, old.mask, old.modelMask, ...old.candidates.map((c) => c.asset))
      set((s) => ({ seg, stale: complete(s.stale, 1) }))
    },
    setRaw: (glb, meta) => {
      drop(get().raw)
      set((s) => ({ raw: asset(glb), rawMeta: meta, stale: complete(s.stale, 2) }))
    },
    setPrint: (glb, report) => {
      drop(get().print)
      set((s) => ({ print: asset(glb), report, stale: complete(s.stale, 3) }))
    },
    setParts: (glb, parts, meta) => {
      drop(get().parts)
      set((s) => ({
        parts: asset(glb),
        partInfo: parts,
        partsMeta: meta,
        selected: [],
        hovered: null,
        colorMap: assignFilaments(parts.map((p) => p.color), s.colorMap, s.palette.length),
        stale: complete(s.stale, 4),
      }))
    },

    setPalette: (palette) =>
      set((s) => {
        const p = palette.slice(0, MAX_FILAMENTS)
        return { palette: p, colorMap: assignFilaments(s.partInfo.map((x) => x.color), s.colorMap, p.length) }
      }),
    assign: (partIds, filament) =>
      set((s) => {
        const colorMap = { ...s.colorMap }
        for (const p of s.partInfo) if (partIds.includes(p.id)) colorMap[p.color] = filament
        return { colorMap }
      }),

    toast: (message, code = 'error') =>
      set((s) => ({ toasts: [...s.toasts, { id: ++toastId, message, code }] })),
    dismiss: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

    runSegment: async (maskIndex) => {
      const s = get()
      if (!s.image) return
      const { mode, text, points, box, hardEdge } = s.prompt
      const opts = {
        ...(mode === 'text' ? { text } : {}),
        ...(mode === 'points' && points.length ? { points } : {}),
        ...(mode === 'box' && box ? { box } : {}),
        ...(maskIndex !== undefined ? { mask_index: maskIndex } : {}),
        ...(hardEdge ? { hard_edge: true } : {}),
        ...saving(),
      }
      await task(1, async () => {
        const r = await api.segment(s.image!.blob, opts)
        const png = (b: string) => b64Blob(b, 'image/png')
        const mask = asset(await png(r.mask_png))
        get().setSeg({
          cutout: asset(await png(r.cutout_png)),
          mask,
          modelMask: mask,
          candidates: await Promise.all(
            r.candidates.map(async (c) => ({ asset: asset(await png(c.preview_png)), score: c.score })),
          ),
          chosen: r.chosen,
        })
        ranIn(r.run_dir)
      })
    },

    loadMask: async () => {
      const seg = get().seg
      if (!seg) return set({ maskEdit: null })
      const m = await decodeMask(seg.mask.blob)
      if (get().seg?.mask !== seg.mask) return // replaced while decoding
      const cur = get().maskEdit
      // The mask just applied comes back unchanged: keep the undo history.
      const same = cur && cur.w === m.w && cur.h === m.h && cur.data.every((v, i) => v === m.data[i])
      set((s) => ({
        maskEdit: {
          ...m,
          undo: same ? cur.undo : [],
          redo: same ? cur.redo : [],
          dirty: false,
          rev: (s.maskEdit?.rev ?? 0) + 1,
        },
      }))
    },
    /** Call before changing maskEdit.data. */
    snapshot: () => {
      const m = get().maskEdit
      if (m) set({ maskEdit: { ...m, undo: [...m.undo, m.data.slice()].slice(-UNDO_STEPS), redo: [] } })
    },
    edited: () => {
      const m = get().maskEdit
      if (m && !m.dirty) set({ maskEdit: { ...m, dirty: true } })
    },
    undoMask: () => {
      const m = get().maskEdit
      const prev = m?.undo.at(-1)
      if (!m || !prev) return
      const redo = [...m.redo, m.data]
      set({ maskEdit: { ...m, data: prev, undo: m.undo.slice(0, -1), redo, dirty: true, rev: m.rev + 1 } })
    },
    redoMask: () => {
      const m = get().maskEdit
      const next = m?.redo.at(-1)
      if (!m || !next) return
      const undo = [...m.undo, m.data].slice(-UNDO_STEPS)
      set({ maskEdit: { ...m, data: next, undo, redo: m.redo.slice(0, -1), dirty: true, rev: m.rev + 1 } })
    },
    resetMask: async () => {
      const seg = get().seg
      if (!seg) return
      const m = await decodeMask(seg.modelMask.blob)
      const cur = get().maskEdit
      if (!cur || cur.w !== m.w || cur.h !== m.h) return
      get().snapshot()
      set({ maskEdit: { ...get().maskEdit!, data: m.data, dirty: true, rev: cur.rev + 1 } })
    },
    growMask: (px) => {
      get().snapshot()
      const m = get().maskEdit
      if (!m || !px) return
      set({ maskEdit: { ...m, data: growShrink(m, px).data, dirty: true, rev: m.rev + 1 } })
    },
    applyMaskEdits: async () => {
      const s = get()
      if (!s.image || !s.seg || !s.maskEdit) return
      const { image, maskEdit } = s
      await task(1, async () => {
        const opts = { ...s.maskOpts, hard_edge: s.prompt.hardEdge, ...saving() }
        const r = await api.segmentEdit(image.blob, await encodeMask(maskEdit), opts)
        const png = (b: string) => b64Blob(b, 'image/png')
        const cutout = asset(await png(r.cutout_png))
        const mask = asset(await png(r.mask_png))
        const old = get().seg!
        drop(old.cutout, old.mask === old.modelMask ? null : old.mask)
        set((st) => ({ seg: { ...old, cutout, mask }, stale: complete(st.stale, 1) }))
        ranIn(r.run_dir)
      })
    },

    runGenerate: async (newSeed) => {
      if (newSeed) set((s) => ({ genOpts: { ...s.genOpts, seed: randomSeed() } }))
      const s = get()
      if (!s.seg) return
      await task(2, async () => {
        const r = await api.generate(s.seg!.cutout.blob, { ...s.genOpts, ...saving() }, onProgress)
        get().setRaw(await b64Blob(r.glb, 'model/gltf-binary'), r.meta)
        ranIn(r.run_dir)
      })
    },

    runPrep: async () => {
      const s = get()
      if (!s.raw) return
      await task(3, async () => {
        set({ progress: { pct: 0, msg: 'repairing, scaling and checking' } })
        const r = await api.postprocess(s.raw!.blob, { ...s.prepOpts, ...saving() })
        get().setPrint(await b64Blob(r.glb, 'model/gltf-binary'), r.report)
        ranIn(r.run_dir)
      })
    },

    runParts: async (point) => {
      const s = get()
      const input = point ? (s.parts ?? s.print) : s.print
      if (!input) return
      const opts = point
        ? { mode: 'click', points: [point], granularity: s.granularity }
        : { mode: 'auto', n_parts: s.nParts }
      await task(4, async () => {
        const r = await api.parts(input.blob, { ...opts, ...saving() }, onProgress)
        get().setParts(await b64Blob(r.glb, 'model/gltf-binary'), r.parts, r.meta)
        ranIn(r.run_dir)
      })
    },

    mergeSelected: async () => {
      const s = get()
      if (!s.parts || s.selected.length < 2) return
      await task(4, async () => {
        const r = await api.merge(s.parts!.blob, { part_ids: s.selected, ...saving() })
        get().setParts(await b64Blob(r.glb, 'model/gltf-binary'), r.parts, r.meta)
        ranIn(r.run_dir)
      })
    },

    runExport: async () => {
      const s = get()
      if (!s.parts) return null
      const { partSlot } = filamentSlots(partColors(s))
      return task(5, async () => {
        const r = await api.export(s.parts!.blob, {
          colors: partColors(s),
          filament_map: partSlot,
          fmt: s.fmt,
          ...saving(),
        })
        set({ exportWarnings: r.warnings })
        ranIn(r.runDir)
        return r
      })
    },
  }
})

/** part id -> the hex of its filament */
export function partColors(s: Pick<State, 'partInfo' | 'palette' | 'colorMap'>): Record<number, string> {
  return Object.fromEntries(s.partInfo.map((p) => [p.id, s.palette[s.colorMap[p.color] ?? 0]]))
}
