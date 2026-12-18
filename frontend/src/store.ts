import { create } from 'zustand'
import { api, ApiError, b64Blob, type ConsistencyReport, type PartInfo, type Report } from './api'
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

export type PreMode = 'none' | 'shading_classical' | 'shading_model'
export interface PreOpts {
  mode: PreMode
  tint_rgb: [number, number, number]
  smoothing: number
  keep_dark_features: boolean
  shading_gain: number
  shading_gamma: number
  n_albedo_clusters: 'auto' | number
}
/** The preprocessed image (colour removed), with its debug maps. The cutout stays in seg. */
export interface PreResult {
  image: Asset
  clusters: Asset
  shading: Asset
  meta: { mode: PreMode; options_hash: string; clusters: { mean_rgb: number[]; fraction: number }[] } & Record<string, unknown>
}
export const PRE_DEBOUNCE_MS = 300

/** Multi-view: the same object in the same pose, photographed from up to four sides. */
export type ViewName = 'front' | 'left' | 'back' | 'right'
export const VIEWS: ViewName[] = ['front', 'left', 'back', 'right']
export type Generator = 'auto' | 'direct3d_s2' | 'hunyuan3d_2mv'
export const GENERATOR_LABEL: Record<Exclude<Generator, 'auto'>, string> = {
  direct3d_s2: 'Direct3D-S2',
  hunyuan3d_2mv: 'Hunyuan3D-2mv',
}

/** What generator "auto" picks for these views, and why (the backend's rule). */
export function autoGenerator(views: ViewName[]): { pick: Exclude<Generator, 'auto'>; why: string } {
  const pick = views.length > 1 ? 'hunyuan3d_2mv' : 'direct3d_s2'
  const n = `${views.length} view${views.length === 1 ? '' : 's'}`
  return { pick, why: `${n} → ${GENERATOR_LABEL[pick]}` }
}

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31)

const runId = () => {
  const d = new Date()
  const p = (n: number) => String(n).padStart(2, '0')
  const stamp = `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`
  return `${stamp}_${Math.random().toString(16).slice(2, 6)}`
}

const emptyView = () => ({
  image: null as Asset | null,
  prompt: {
    mode: 'auto' as PromptMode,
    text: '',
    points: [] as Point[],
    box: null as Box | null,
    hardEdge: true, // 0/1 alpha: no half-transparent matte for the generator to turn into flaky sheets
  },
  seg: null as SegResult | null,
  maskEdit: null as MaskEdit | null,
  pre: null as PreResult | null,
})
/** One view's inputs and results; the frontend keeps them, the server never does. */
export type View = ReturnType<typeof emptyView>
const VIEW_KEYS = Object.keys(emptyView()) as (keyof View)[]
const emptyViews = () => Object.fromEntries(VIEWS.map((v) => [v, emptyView()])) as Record<ViewName, View>

const initial = {
  step: 1 as Step,
  stale: FRESH as Stale,
  views: emptyViews(),
  active: 'front' as ViewName,
  /** The active view's fields, mirrored from views[active] (kept in sync by the store's set):
   * the segment and preprocess UI edit "the current view" through them. */
  ...emptyView(),
  maskTool: 'view' as MaskTool,
  brushPx: 40, // on screen
  maskOpacity: 0.5,
  /** /api/segment/apply-mask options, besides the prompt's hard edge */
  maskOpts: { keep_largest: false, fill_small_holes: false, matte_edge: false },
  growPx: 10, // photo pixels
  preOpts: {
    mode: 'none',
    tint_rgb: [204, 199, 191],
    smoothing: 0.5,
    keep_dark_features: true,
    shading_gain: 1,
    shading_gamma: 1,
    n_albedo_clusters: 'auto',
  } as PreOpts,
  useCutout: false, // A/B: generate from the cutouts even when preprocessed images exist
  generator: 'auto' as Generator,
  /** views to send to Generate (front is always sent) */
  include: { front: true, left: true, back: true, right: true } as Record<ViewName, boolean>,
  genOpts: {
    resolution: 512 as 512 | 1024,
    octree_resolution: 380 as 256 | 380 | 512,
    steps: 50,
    guidance: null as number | null, // null: the model's default
    seed: randomSeed(),
  },
  /** backend warnings about masks that disagree between views (/api/views/check) */
  viewWarnings: [] as string[],
  raw: null as Asset | null,
  rawMeta: null as Record<string, unknown> | null,
  consistency: null as ConsistencyReport | null,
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

export type GenInput = { asset: Asset; variant: 'cutout' | PreMode; hash: string | null }

export interface State extends Data {
  set: (patch: Partial<Data>) => void
  /** Patch one view; also the mirrored top-level fields when it is the active one. */
  setView: (view: ViewName, patch: Partial<View>) => void
  switchView: (view: ViewName) => void
  /** Swap the left and right views (all their state) when they were labelled the wrong way. */
  swapSides: () => void
  copyPromptToAll: () => void
  setImage: (file: Blob, view?: ViewName) => void
  setSeg: (seg: SegResult, view?: ViewName) => void
  setPre: (pre: PreResult | null, view?: ViewName) => void
  setPreOpts: (patch: Partial<PreOpts>) => void
  setUseCutout: (on: boolean) => void
  /** what Generate will send for a view: its preprocessed image, or its cutout */
  genInput: (view?: ViewName) => GenInput | null
  /** every segmented, included view's input; front first */
  genInputs: () => Partial<Record<ViewName, GenInput>>
  /** segmented views whose preprocessing differs from the others' (or is missing) */
  preMismatch: () => ViewName[]
  /** The original photos, for colour stages (never the preprocessed images). */
  colourSources: () => Partial<Record<ViewName, Asset>>
  refreshViewWarnings: () => Promise<void>
  runPreprocess: () => Promise<void>
  schedulePreprocess: () => void
  setRaw: (glb: Blob, meta: Record<string, unknown>, consistency?: ConsistencyReport | null) => void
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

/** The `view` option that files a request's saved outputs under views/<view>/. */
const viewOpt = (v: ViewName) => ({ view: v })

let toastId = 0
let preCtrl: AbortController | null = null
let preTimer: ReturnType<typeof setTimeout> | undefined
/** A new cutout: later steps are stale, except Preprocess "None", which is done at once. */
const segmented = (s: State): Stale => {
  const st = complete(s.stale, 1)
  return s.preOpts.mode === 'none' ? complete(st, 2) : st
}
const dropPre = (p: PreResult | null) => {
  if (p) drop(p.image, p.clusters, p.shading)
}

export const useStore = create<State>()((rawSet, get) => {
  /** set, keeping views[active] in step with the mirrored top-level view fields. */
  const set = (patch: Partial<State> | ((s: State) => Partial<State>)) =>
    rawSet((s) => {
      const p = typeof patch === 'function' ? patch(s) : patch
      const keys = VIEW_KEYS.filter((k) => k in p)
      if (!keys.length || 'views' in p) return p
      const mirrored = Object.fromEntries(keys.map((k) => [k, p[k]]))
      return { ...p, views: { ...s.views, [s.active]: { ...s.views[s.active], ...mirrored } } }
    })
  const setView = (view: ViewName, patch: Partial<View>) =>
    rawSet((s) => ({
      views: { ...s.views, [view]: { ...s.views[view], ...patch } },
      ...(view === s.active ? patch : {}),
    }))
  const dropView = (v: View) => {
    drop(v.image)
    dropPre(v.pre)
    if (v.seg) drop(v.seg.cutout, v.seg.mask, v.seg.modelMask, ...v.seg.candidates.map((c) => c.asset))
  }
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
    setView,
    switchView: (view) => rawSet((s) => ({ active: view, ...s.views[view], maskTool: 'view' })),
    swapSides: () =>
      rawSet((s) => {
        const views = { ...s.views, left: s.views.right, right: s.views.left }
        return { views, ...views[s.active], stale: complete(s.stale, 2) }
      }),
    copyPromptToAll: () =>
      rawSet((s) => {
        const views = { ...s.views }
        for (const v of VIEWS) views[v] = { ...views[v], prompt: { ...views[v].prompt, mode: 'text', text: s.prompt.text } }
        return { views, prompt: views[s.active].prompt }
      }),

    setImage: (file, view) => {
      const s = get()
      const v = view ?? s.active
      if (VIEWS.some((o) => o !== v && s.views[o].image)) {
        // another photo of the same object: only this view and Generate onward change
        dropView(s.views[v])
        setView(v, { ...emptyView(), prompt: s.views[v].prompt, image: asset(file) })
        set((st) => ({ stale: complete(st.stale, 2), viewWarnings: [] }))
        return
      }
      drop(s.raw, s.print, s.parts)
      for (const o of VIEWS) dropView(s.views[o])
      const views = emptyViews()
      views[v].image = asset(file)
      rawSet({
        ...initial,
        palette: s.palette,
        saveOutputs: s.saveOutputs,
        genOpts: { ...s.genOpts, seed: randomSeed() },
        preOpts: s.preOpts,
        prepOpts: s.prepOpts,
        brushPx: s.brushPx,
        maskOpacity: s.maskOpacity,
        maskOpts: s.maskOpts,
        growPx: s.growPx,
        fmt: s.fmt,
        toasts: s.toasts,
        generator: s.generator,
        runId: runId(),
        views,
        active: v,
        ...views[v],
      })
    },

    setSeg: (seg, view) => {
      const v = view ?? get().active
      const old = get().views[v]
      if (old.seg) drop(old.seg.cutout, old.seg.mask, old.seg.modelMask, ...old.seg.candidates.map((c) => c.asset))
      dropPre(old.pre)
      setView(v, { seg, pre: null }) // this view's preprocess result no longer matches
      set((s) => ({ stale: segmented(s) }))
      void get().refreshViewWarnings()
    },
    setPre: (pre, view) => {
      const v = view ?? get().active
      dropPre(get().views[v].pre)
      setView(v, { pre })
      set((s) => ({ stale: complete(s.stale, 2) }))
    },
    setPreOpts: (patch) => {
      // Generate onward no longer matches; the preprocess step re-runs (debounced). A result of
      // another mode is dropped, not shown as stale.
      // Same options for every view: all views' results follow the change.
      const s = get()
      const modeChange = !!patch.mode && patch.mode !== s.preOpts.mode
      if (modeChange)
        for (const v of VIEWS) {
          dropPre(s.views[v].pre)
          setView(v, { pre: null })
        }
      const anyPre = VIEWS.some((v) => get().views[v].pre)
      set({ preOpts: { ...s.preOpts, ...patch }, stale: { ...complete(s.stale, 2), 2: anyPre } })
    },
    setUseCutout: (on) => set((s) => ({ useCutout: on, stale: complete(s.stale, 2) })),
    genInput: (view) => {
      const s = get()
      const { seg, pre } = s.views[view ?? s.active]
      if (!seg) return null
      if (s.useCutout || s.preOpts.mode === 'none' || !pre) return { asset: seg.cutout, variant: 'cutout', hash: null }
      return { asset: pre.image, variant: pre.meta.mode, hash: pre.meta.options_hash }
    },
    genInputs: () => {
      const s = get()
      const out: Partial<Record<ViewName, GenInput>> = {}
      for (const v of VIEWS) {
        const input = s.include[v] || v === 'front' ? s.genInput(v) : null
        if (input) out[v] = input
      }
      return out
    },
    preMismatch: () => {
      const s = get()
      const segd = VIEWS.filter((v) => s.views[v].seg)
      if (s.preOpts.mode === 'none' || s.useCutout || segd.length < 2) return []
      const key = (v: ViewName) => s.views[v].pre?.meta.options_hash ?? 'missing'
      const counts = new Map<string, number>()
      for (const v of segd) counts.set(key(v), (counts.get(key(v)) ?? 0) + 1)
      const common = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0]
      return segd.filter((v) => key(v) !== common || key(v) === 'missing')
    },
    colourSources: () => {
      // TODO(colour stages): pick, per part, the view that sees it most directly (its normal
      // against each view's direction), and sample that view's original photo; never pre.image.
      const s = get()
      return Object.fromEntries(VIEWS.filter((v) => s.views[v].image).map((v) => [v, s.views[v].image!]))
    },
    refreshViewWarnings: async () => {
      const s = get()
      const cutouts = Object.fromEntries(VIEWS.filter((v) => s.views[v].seg).map((v) => [v, s.views[v].seg!.cutout.blob]))
      if (Object.keys(cutouts).length < 2) return set({ viewWarnings: [] })
      try {
        const r = await api.checkViews(cutouts)
        set({ viewWarnings: r.warnings })
      } catch {
        // advisory only: a failed check leaves the last warnings
      }
    },

    runPreprocess: async () => {
      preCtrl?.abort()
      const s = get()
      const views = VIEWS.filter((v) => s.views[v].seg)
      if (!views.length || (s.busy && s.busy !== 2)) return
      if (s.preOpts.mode === 'none') {
        for (const v of views) get().setPre(null, v)
        return
      }
      const ctrl = new AbortController()
      preCtrl = ctrl
      set({ busy: 2, progress: null })
      try {
        // the same options for every view, one request each
        for (const v of views) {
          const cutout = s.views[v].seg!.cutout.blob
          const opts = { ...s.preOpts, ...saving(), ...viewOpt(v) }
          const r = await api.preprocess(cutout, opts, onProgress, ctrl.signal)
          const png = (b: string) => b64Blob(b, 'image/png')
          const [image, clusters, shading] = await Promise.all([png(r.rgba_png), png(r.clusters_png!), png(r.shading_png!)])
          if (ctrl.signal.aborted) return
          if (get().views[v].seg?.cutout.blob !== cutout) continue // re-segmented meanwhile
          get().setPre({ image: asset(image), clusters: asset(clusters), shading: asset(shading), meta: r.meta as PreResult['meta'] }, v)
          ranIn(r.run_dir)
        }
      } catch (e) {
        if (ctrl.signal.aborted) return
        const err = e instanceof ApiError ? e : new ApiError(String(e), 'client_error')
        get().toast(err.message, err.code)
      } finally {
        if (preCtrl === ctrl) {
          preCtrl = null
          set({ busy: null, progress: null })
        }
      }
    },
    schedulePreprocess: () => {
      clearTimeout(preTimer)
      preTimer = setTimeout(() => get().runPreprocess(), PRE_DEBOUNCE_MS)
    },
    setRaw: (glb, meta, consistency = null) => {
      drop(get().raw)
      set((s) => ({ raw: asset(glb), rawMeta: meta, consistency, stale: complete(s.stale, 3) }))
    },
    setPrint: (glb, report) => {
      drop(get().print)
      set((s) => ({ print: asset(glb), report, stale: complete(s.stale, 4) }))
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
        stale: complete(s.stale, 5),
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
      const v = s.active
      if (!s.image) return
      const { mode, text, points, box, hardEdge } = s.prompt
      const opts = {
        ...(mode === 'text' ? { text } : {}),
        ...(mode === 'points' && points.length ? { points } : {}),
        ...(mode === 'box' && box ? { box } : {}),
        ...(maskIndex !== undefined ? { mask_index: maskIndex } : {}),
        ...(hardEdge ? { hard_edge: true } : {}),
        ...saving(),
        ...viewOpt(v),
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
        }, v)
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
      const { image, maskEdit, active: v } = s
      await task(1, async () => {
        const opts = { ...s.maskOpts, hard_edge: s.prompt.hardEdge, ...saving(), ...viewOpt(v) }
        const r = await api.segmentEdit(image.blob, await encodeMask(maskEdit), opts)
        const png = (b: string) => b64Blob(b, 'image/png')
        const cutout = asset(await png(r.cutout_png))
        const mask = asset(await png(r.mask_png))
        const view = get().views[v]
        const old = view.seg!
        drop(old.cutout, old.mask === old.modelMask ? null : old.mask)
        dropPre(view.pre)
        setView(v, { seg: { ...old, cutout, mask }, pre: null })
        set((st) => ({ stale: segmented(st) }))
        void get().refreshViewWarnings()
        ranIn(r.run_dir)
      })
    },

    runGenerate: async (newSeed) => {
      if (newSeed) set((s) => ({ genOpts: { ...s.genOpts, seed: randomSeed() } }))
      const s = get()
      const inputs = s.genInputs()
      if (!inputs.front) return
      const entries = Object.entries(inputs) as [ViewName, GenInput][]
      await task(3, async () => {
        const opts = {
          ...s.genOpts,
          generator: s.generator,
          input_variant: Object.fromEntries(entries.map(([v, i]) => [v, i.variant])),
          preprocess_hash: inputs.front!.hash,
          ...saving(),
        }
        const blobs = Object.fromEntries(entries.map(([v, i]) => [v, i.asset.blob]))
        const r = await api.generate(blobs, opts, onProgress)
        get().setRaw(await b64Blob(r.glb, 'model/gltf-binary'), r.meta, r.consistency)
        ranIn(r.run_dir)
      })
    },

    runPrep: async () => {
      const s = get()
      if (!s.raw) return
      await task(4, async () => {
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
      await task(5, async () => {
        const r = await api.parts(input.blob, { ...opts, ...saving() }, onProgress)
        get().setParts(await b64Blob(r.glb, 'model/gltf-binary'), r.parts, r.meta)
        ranIn(r.run_dir)
      })
    },

    mergeSelected: async () => {
      const s = get()
      if (!s.parts || s.selected.length < 2) return
      await task(5, async () => {
        const r = await api.merge(s.parts!.blob, { part_ids: s.selected, ...saving() })
        get().setParts(await b64Blob(r.glb, 'model/gltf-binary'), r.parts, r.meta)
        ranIn(r.run_dir)
      })
    },

    runExport: async () => {
      const s = get()
      if (!s.parts) return null
      const { partSlot } = filamentSlots(partColors(s))
      return task(6, async () => {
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
