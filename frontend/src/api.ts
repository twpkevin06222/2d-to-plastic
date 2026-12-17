import { parseNdjson } from './ndjson'

export interface Candidate { preview_png: string; score: number }
export interface SegmentResponse {
  cutout_png: string
  mask_png: string
  candidates: Candidate[]
  chosen: number
  bbox: [number, number, number, number]
  scale: number
  meta: Record<string, number>
  run_dir: string | null
}
export interface SegmentEditResponse {
  cutout_png: string
  mask_png: string
  bbox: [number, number, number, number]
  scale: number
  meta: Record<string, number>
  run_dir: string | null
}
export interface PreprocessData {
  rgba_png: string
  clusters_png: string | null
  shading_png: string | null
  meta: Record<string, unknown>
  run_dir: string | null
}
export interface ConsistencyView {
  iou: number
  verdict: 'ok' | 'check' | 'bad'
  overlay_png: string
  swapped_iou: number | null
}
export interface ConsistencyReport {
  views: Partial<Record<'front' | 'left' | 'back' | 'right', ConsistencyView>>
  verdict: 'ok' | 'check' | 'bad'
  hint: string | null
}
export interface GenerateData {
  glb: string
  meta: Record<string, unknown>
  consistency: ConsistencyReport | null
  run_dir: string | null
}
export interface Report {
  watertight: boolean
  is_volume: boolean
  n_bodies: number
  bbox_mm: [number, number, number]
  volume_cm3: number | null
  faces_before: number
  faces_after: number
  components_removed: number
  repair: string | null
  base_cut_mm: number
  thin_wall: { threshold_mm: number; fraction: number; face_indices: number[] }
  overhang_fraction: number
  flags: string[]
}
export interface PostprocessResponse { glb: string; report: Report; run_dir: string | null }
export interface PartInfo {
  id: number
  name: string
  color: string
  faces: number
  valid_volume: boolean
  watertight: boolean
  thin: boolean
}
export interface PartsData {
  glb: string
  parts: PartInfo[]
  meta: Record<string, unknown>
  run_dir: string | null
}
export interface Progress { type: 'progress'; stage: string; pct: number; msg: string }
export interface ErrorEvent {
  type: 'error'
  stage: string
  code: string
  message: string
  vram?: Record<string, unknown>
}
type Event<T> = Progress | ErrorEvent | { type: 'result'; stage: string; data: T }

export class ApiError extends Error {
  code: string
  constructor(message: string, code = 'http_error') {
    super(message)
    this.code = code
  }
}

export interface Saving { save_outputs: boolean; run_id: string }

async function post(
  path: string,
  field: string, // the main file's form field: image, glb or view_front
  file: Blob,
  options: object,
  extra: Record<string, Blob> = {},
  signal?: AbortSignal,
) {
  const body = new FormData()
  body.append(field, file, field === 'glb' ? 'input.glb' : 'input.png')
  for (const [name, blob] of Object.entries(extra)) body.append(name, blob, `${name}.png`)
  body.append('options', JSON.stringify(options))
  let r: Response
  try {
    r = await fetch(path, { method: 'POST', body, signal })
  } catch (e) {
    if (signal?.aborted) throw e
    throw new ApiError('cannot reach the API server', 'offline')
  }
  if (!r.ok) throw await httpError(r)
  return r
}

async function httpError(r: Response): Promise<ApiError> {
  const body = await r.json().catch(() => null)
  const d = body?.detail
  if (d && typeof d === 'object' && 'message' in d) return new ApiError(d.message, d.code)
  if (Array.isArray(d)) {
    const msg = d.map((e) => `${(e.loc ?? []).join('.')}: ${e.msg}`).join('; ')
    return new ApiError(msg, 'invalid_options')
  }
  return new ApiError(typeof d === 'string' ? d : `HTTP ${r.status}`, `http_${r.status}`)
}

async function json<T>(
  path: string, field: string, file: Blob, options: object, extra?: Record<string, Blob>,
) {
  return (await (await post(path, field, file, options, extra)).json()) as T
}

/** POST, then follow the NDJSON events: progress to onProgress, the result returned, an error
 * event thrown as ApiError. */
async function stream<T>(
  path: string,
  field: string,
  file: Blob,
  options: object,
  onProgress: (p: Progress) => void,
  signal?: AbortSignal,
  extra: Record<string, Blob> = {},
): Promise<T> {
  const r = await post(path, field, file, options, extra, signal)
  if (!r.body) throw new ApiError('empty response')
  for await (const ev of parseNdjson<Event<T>>(r.body)) {
    if (ev.type === 'progress') onProgress(ev)
    else if (ev.type === 'result') return ev.data
    else throw new ApiError(ev.message, ev.code)
  }
  throw new ApiError('the stream ended without a result')
}

export async function b64Blob(b64: string, type: string): Promise<Blob> {
  const blob = await (await fetch(`data:${type};base64,${b64}`)).blob()
  return blob
}

export const api = {
  segment: (image: Blob, o: object) => json<SegmentResponse>('/api/segment', 'image', image, o),
  segmentEdit: (image: Blob, mask: Blob, o: object) =>
    json<SegmentEditResponse>('/api/segment/apply-mask', 'image', image, o, { mask }),
  /** classical mode answers JSON; model mode streams NDJSON like the other GPU stages */
  async preprocess(cutout: Blob, o: { mode: string }, p: (p: Progress) => void, signal?: AbortSignal) {
    if (o.mode === 'shading_model') return stream<PreprocessData>('/api/preprocess', 'image', cutout, o, p, signal)
    const r = await post('/api/preprocess', 'image', cutout, o, {}, signal)
    return (await r.json()) as PreprocessData
  },
  /** views: front required, plus any of left, back, right */
  generate: (views: Record<string, Blob>, o: object, p: (p: Progress) => void) => {
    const { front, ...rest } = views
    const extra = Object.fromEntries(Object.entries(rest).map(([v, b]) => [`view_${v}`, b]))
    return stream<GenerateData>('/api/generate', 'view_front', front, o, p, undefined, extra)
  },
  checkViews: (views: Record<string, Blob>) => {
    const { front, ...rest } = views
    const extra = Object.fromEntries(Object.entries(rest).map(([v, b]) => [`view_${v}`, b]))
    if (!front) {
      const [[k, b], ...others] = Object.entries(extra)
      return json<{ warnings: string[] }>('/api/views/check', k, b, {}, Object.fromEntries(others))
    }
    return json<{ warnings: string[] }>('/api/views/check', 'view_front', front, {}, extra)
  },
  postprocess: (glb: Blob, o: object) =>
    json<PostprocessResponse>('/api/postprocess', 'glb', glb, o),
  parts: (glb: Blob, o: object, p: (p: Progress) => void) =>
    stream<PartsData>('/api/parts', 'glb', glb, o, p),
  merge: (glb: Blob, o: object) => json<PartsData>('/api/parts/merge', 'glb', glb, o),
  async export(glb: Blob, o: object) {
    const r = await post('/api/export', 'glb', glb, o)
    const name = /filename="([^"]+)"/.exec(r.headers.get('content-disposition') ?? '')?.[1]
    return {
      blob: await r.blob(),
      filename: name ?? 'model.3mf',
      warnings: JSON.parse(r.headers.get('x-export-warnings') ?? '[]') as string[],
      runDir: r.headers.get('x-run-dir'),
    }
  },
  async status() {
    const r = await fetch('/api/models/status')
    if (!r.ok) throw new ApiError(`HTTP ${r.status}`)
    return (await r.json()) as ModelsStatus
  },
  async unload() {
    await fetch('/api/models/unload', { method: 'POST' })
  },
}

export interface ModelsStatus {
  budget_gb: number
  loaded_est_gb: number
  models: { name: string; loaded: boolean; available: boolean }[]
  vram: { available: boolean; allocated_gb?: number; total_gb?: number; free_gb?: number }
}
