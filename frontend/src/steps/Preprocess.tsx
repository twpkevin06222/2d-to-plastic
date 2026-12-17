import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useStore, VIEWS, type PreMode } from '../store'
import { ProgressBar } from '../ui'
import { PreStrip } from './Views'

const MODEL = 'marigold_iid_lighting'
const MODES: [PreMode, string][] = [
  ['none', 'None'],
  ['shading_classical', 'Remove colour (classical)'],
  ['shading_model', 'Remove colour (model)'],
]

const hex = (rgb: number[]) => `#${rgb.map((v) => v.toString(16).padStart(2, '0')).join('')}`
const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number]

/** Whether the intrinsic model's weights are on the server. */
function useModelAvailable() {
  const [ok, setOk] = useState(false)
  useEffect(() => {
    api.status().then(
      (s) => setOk(!!s.models.find((m) => m.name === MODEL)?.available),
      () => setOk(false),
    )
  }, [])
  return ok
}

export function PreprocessPanel() {
  const { views, pre, preOpts: o, busy, set, setPreOpts, runPreprocess, schedulePreprocess } = useStore()
  const modelOk = useModelAvailable()
  // Live re-run (debounced) when the options or any view's cutout change; not for the GPU model.
  const segd = VIEWS.filter((v) => views[v].seg)
  const allDone = segd.every((v) => views[v].pre)
  const key = `${JSON.stringify(o)} ${segd.map((v) => views[v].seg!.cutout.url).join(' ')}`
  const last = useRef(allDone || o.mode === 'none' ? key : '')
  useEffect(() => {
    if (key === last.current || o.mode === 'shading_model') return
    last.current = key
    schedulePreprocess()
  }, [key, o.mode, schedulePreprocess])

  const slider = (id: keyof typeof o, label: string, min: number, max: number, step: number) => (
    <label className="field" htmlFor={`pre-${id}`}>
      <span>
        {label}: {Number(o[id]).toFixed(2)}
      </span>
      <input
        id={`pre-${id}`}
        type="range"
        min={min}
        max={max}
        step={step}
        value={Number(o[id])}
        onChange={(e) => setPreOpts({ [id]: Number(e.target.value) })}
      />
    </label>
  )
  return (
    <>
      <section>
        <p className="note">
          Optional. Removes fur and surface colour markings but keeps the photo's light and shadow, so
          colour boundaries do not become ridges in the 3D model. Colours later on still come from the
          original cutout.
        </p>
        <div className="segmented vertical" role="radiogroup" aria-label="Preprocess mode">
          {MODES.filter(([m]) => m !== 'shading_model' || modelOk || o.mode === m).map(([m, label]) => (
            <button
              key={m}
              id={`pre-mode-${m}`}
              role="radio"
              aria-checked={o.mode === m}
              className={o.mode === m ? 'on' : ''}
              onClick={() => setPreOpts({ mode: m })}
            >
              {label}
            </button>
          ))}
        </div>
      </section>
      {o.mode !== 'none' && (
        <section>
          {slider('smoothing', 'Smoothing', 0, 1, 0.05)}
          {slider('shading_gain', 'Shading gain', 0.25, 2, 0.05)}
          {slider('shading_gamma', 'Gamma', 0.25, 3, 0.05)}
          <label className="field" htmlFor="pre-tint">
            <span>Tint</span>
            <input
              id="pre-tint"
              type="color"
              value={hex(o.tint_rgb)}
              onChange={(e) => setPreOpts({ tint_rgb: rgb(e.target.value) })}
            />
          </label>
          <label className="check">
            <input
              id="pre-dark"
              type="checkbox"
              checked={o.keep_dark_features}
              onChange={(e) => setPreOpts({ keep_dark_features: e.target.checked })}
            />
            Keep eyes and nose dark
          </label>
          <label className="field" htmlFor="pre-clusters">
            <span>Colour clusters</span>
            <select
              id="pre-clusters"
              value={String(o.n_albedo_clusters)}
              onChange={(e) =>
                setPreOpts({ n_albedo_clusters: e.target.value === 'auto' ? 'auto' : Number(e.target.value) })
              }
            >
              <option value="auto">auto</option>
              {[1, 2, 3, 4, 5].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          {o.mode === 'shading_model' && (
            <button id="run-preprocess" className="primary" disabled={!!busy} onClick={runPreprocess}>
              Run on GPU
            </button>
          )}
          <ProgressBar step={2} />
          {pre && (
            <p className="note">
              {pre.meta.clusters.length} colour cluster(s):{' '}
              {pre.meta.clusters.map((c, i) => (
                <span key={i} className="swatch" title={`${Math.round(c.fraction * 100)} %`}
                  style={{ background: `rgb(${c.mean_rgb.join(',')})` }} />
              ))}
            </p>
          )}
        </section>
      )}
      <section>
        <button
          id="accept-preprocess"
          className="primary"
          disabled={o.mode !== 'none' && !allDone}
          onClick={() => set({ step: 3 })}
        >
          Next: generate
        </button>
      </section>
      <PreStrip />
    </>
  )
}

type Layer = 'result' | 'clusters' | 'shading'

/** Before / after over the cutout, with the debug maps. */
export function PreprocessView() {
  const { seg, pre, preOpts } = useStore()
  const [split, setSplit] = useState(50)
  const [layer, setLayer] = useState<Layer>('result')
  if (!seg) return null
  if (preOpts.mode === 'none' || !pre)
    return (
      <div className="empty">
        <img className="cutout" src={seg.cutout.url} alt="cutout" />
        <p>{preOpts.mode === 'none' ? 'No preprocessing: Generate uses the cutout.' : 'Working…'}</p>
      </div>
    )
  const after = layer === 'result' ? pre.image : layer === 'clusters' ? pre.clusters : pre.shading
  return (
    <div className="compare-view">
      <div className="compare">
        <img src={seg.cutout.url} alt="original cutout" />
        <img src={after.url} alt={`preprocessed: ${layer}`} style={{ clipPath: `inset(0 0 0 ${split}%)` }} />
        <div className="compare-line" style={{ left: `${split}%` }} />
      </div>
      <input
        id="compare-split"
        aria-label="Before / after"
        type="range"
        min={0}
        max={100}
        value={split}
        onChange={(e) => setSplit(Number(e.target.value))}
      />
      <div className="segmented" role="radiogroup" aria-label="Show">
        {(['result', 'clusters', 'shading'] as Layer[]).map((l) => (
          <button key={l} role="radio" aria-checked={layer === l} className={layer === l ? 'on' : ''}
            onClick={() => setLayer(l)}>
            {l === 'result' ? 'Result' : l === 'clusters' ? 'Colour clusters' : 'Shading map'}
          </button>
        ))}
      </div>
    </div>
  )
}
