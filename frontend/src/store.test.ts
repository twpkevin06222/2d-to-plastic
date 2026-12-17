import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Report } from './api'
import { complete, FRESH } from './stale'
import { partColors, PRE_DEBOUNCE_MS, type PreResult, useStore } from './store'

const blob = (s = 'x') => new Blob([s])
const seg = () => {
  const a = (s: string) => ({ blob: blob(s), url: URL.createObjectURL(blob(s)) })
  const mask = a('m')
  return { cutout: a('c'), mask, modelMask: mask, candidates: [{ asset: a('p'), score: 0.9 }], chosen: 0 }
}
const report = {} as Report

describe('complete', () => {
  it('marks every later step stale and the step itself fresh', () => {
    expect(complete(FRESH, 2)).toEqual({ 1: false, 2: false, 3: true, 4: true, 5: true, 6: true })
  })
  it('keeps a step stale when it ran on a stale input', () => {
    const s = complete(complete(FRESH, 3), 1) // re-segment after print prep
    expect(complete(s, 3)).toMatchObject({ 3: true, 4: true })
    expect(complete(s, 2)).toMatchObject({ 2: false, 3: true })
  })
})

describe('store invalidation', () => {
  beforeEach(() => useStore.getState().setImage(blob('photo')))

  it('re-running a step leaves earlier results fresh and later ones stale', () => {
    const st = useStore.getState
    st().setSeg(seg())
    st().setRaw(blob('raw'), {})
    st().setPrint(blob('print'), report)
    st().setParts(blob('parts'), [], {})
    expect(st().stale).toMatchObject({ 1: false, 2: false, 3: false, 4: false, 5: false })

    st().setRaw(blob('raw2'), {}) // regenerate
    expect(st().stale).toMatchObject({ 1: false, 2: false, 3: false, 4: true, 5: true })
    expect(st().print).not.toBeNull() // kept, shown as stale

    st().setPrint(blob('print2'), report)
    expect(st().stale).toMatchObject({ 4: false, 5: true })
  })

  it('a new image clears every result and stale flag', () => {
    const st = useStore.getState
    st().setSeg(seg())
    st().setRaw(blob('raw'), {})
    st().setImage(blob('other'))
    expect(st().seg).toBeNull()
    expect(st().raw).toBeNull()
    expect(st().stale).toEqual(FRESH)
  })

  it('revokes the object URL of a replaced artefact', () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL')
    useStore.getState().setRaw(blob('a'), {})
    const old = useStore.getState().raw!.url
    useStore.getState().setRaw(blob('b'), {})
    expect(revoke).toHaveBeenCalledWith(old)
    revoke.mockRestore()
  })

  it('keeps a part’s filament through renumbering, keyed by its server colour', () => {
    const st = useStore.getState
    const part = (id: number, color: string) =>
      ({ id, color, name: '', faces: 1, valid_volume: true, watertight: true, thin: false })
    st().setParts(blob(), [part(0, '#111111'), part(1, '#222222'), part(2, '#333333')], {})
    st().assign([2], 5)
    st().setParts(blob(), [part(0, '#111111'), part(1, '#333333')], {}) // part 1 merged away
    expect(partColors(st())[1]).toBe(st().palette[5])
  })
})

describe('mask undo / redo', () => {
  it('redo replays an undone edit, and a new edit clears redo', () => {
    const st = useStore.getState
    const data = new Uint8Array([0, 0, 0, 0])
    st().set({ maskEdit: { data, w: 2, h: 2, undo: [], redo: [], dirty: false, rev: 0 } })
    st().snapshot()
    st().maskEdit!.data[0] = 1 // a brush stroke
    st().undoMask()
    expect([...st().maskEdit!.data]).toEqual([0, 0, 0, 0])
    st().redoMask()
    expect([...st().maskEdit!.data]).toEqual([1, 0, 0, 0])
    st().undoMask()
    st().snapshot()
    expect(st().maskEdit!.redo).toEqual([])
  })
})

const preResult = (): PreResult => {
  const a = (x: string) => ({ blob: blob(x), url: URL.createObjectURL(blob(x)) })
  return { image: a('g'), clusters: a('k'), shading: a('s'), meta: { mode: 'shading_classical', options_hash: 'h1', clusters: [] } }
}

describe('preprocess invalidation', () => {
  beforeEach(() => useStore.getState().setImage(blob('photo')))

  it('re-segmenting drops the preprocessed image and marks later steps stale', () => {
    const st = useStore.getState
    st().setSeg(seg())
    st().setPreOpts({ mode: 'shading_classical' })
    st().setPre(preResult())
    st().setRaw(blob('raw'), {})
    expect(st().stale).toMatchObject({ 2: false, 3: false })
    st().setSeg(seg()) // segment again, or a mask edit applied
    expect(st().pre).toBeNull()
    expect(st().stale).toMatchObject({ 2: true, 3: true, 4: true })
  })

  it('changing preprocess options invalidates generate onward, not segment', () => {
    const st = useStore.getState
    st().setSeg(seg())
    st().setPreOpts({ mode: 'shading_classical' })
    st().setPre(preResult())
    st().setRaw(blob('raw'), {})
    st().setPreOpts({ smoothing: 0.2 })
    expect(st().stale).toMatchObject({ 1: false, 2: true, 3: true })
    expect(st().seg).not.toBeNull()
  })

  it('generate uses the preprocessed image unless toggled back to the cutout', () => {
    const st = useStore.getState
    st().setSeg(seg())
    expect(st().genInput()).toMatchObject({ variant: 'cutout', asset: st().seg!.cutout })
    st().setPreOpts({ mode: 'shading_classical' })
    st().setPre(preResult())
    expect(st().genInput()).toMatchObject({ variant: 'shading_classical', hash: 'h1', asset: st().pre!.image })
    st().setUseCutout(true)
    expect(st().genInput()).toMatchObject({ variant: 'cutout', hash: null })
  })

  it('switching mode drops the result of the other mode', () => {
    const st = useStore.getState
    st().setSeg(seg())
    st().setPreOpts({ mode: 'shading_classical' })
    st().setPre(preResult())
    st().setPreOpts({ smoothing: 0.1 })
    expect(st().pre).not.toBeNull() // same mode: kept until the re-run replaces it
    st().setPreOpts({ mode: 'shading_model' })
    expect(st().pre).toBeNull()
    expect(st().genInput()).toMatchObject({ variant: 'cutout' })
  })
})

describe('debounced preprocess', () => {
  const signals: AbortSignal[] = []
  beforeEach(() => {
    signals.length = 0
    vi.useFakeTimers()
    vi.stubGlobal('fetch', (_: string, init?: RequestInit) => {
      if (init?.signal) signals.push(init.signal)
      return new Promise((_ok, fail) => init?.signal?.addEventListener('abort', () => fail(new DOMException('aborted', 'AbortError'))))
    })
    useStore.getState().setImage(blob('photo'))
    useStore.getState().setSeg(seg())
    useStore.getState().setPreOpts({ mode: 'shading_classical' })
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('coalesces quick changes into one request', () => {
    const st = useStore.getState
    st().schedulePreprocess()
    vi.advanceTimersByTime(PRE_DEBOUNCE_MS - 50)
    st().schedulePreprocess()
    vi.advanceTimersByTime(PRE_DEBOUNCE_MS - 50)
    expect(signals).toHaveLength(0)
    vi.advanceTimersByTime(100)
    expect(signals).toHaveLength(1)
  })

  it('a new run aborts the one in flight, without an error toast', async () => {
    const st = useStore.getState
    const toasts = st().toasts.length
    const first = st().runPreprocess()
    await vi.waitFor(() => expect(signals).toHaveLength(1))
    st().runPreprocess()
    await first
    expect(signals[0].aborted).toBe(true)
    expect(st().toasts).toHaveLength(toasts)
  })
})
