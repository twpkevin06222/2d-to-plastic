import { useEffect, useState } from 'react'
import { api, type ModelsStatus } from './api'
import { STEPS, type Step } from './stale'
import { useStore, VIEWS } from './store'
import { SegmentPanel } from './steps/Segment'
import { PreprocessPanel } from './steps/Preprocess'
import { GeneratePanel } from './steps/Generate'
import { PrepPanel } from './steps/Prep'
import { PartsPanel } from './steps/Parts'
import { ExportPanel } from './steps/Export'
import { Viewport } from './Viewport'

const TITLES: Record<Step, string> = {
  1: 'Upload & segment',
  2: 'Preprocess',
  3: 'Generate',
  4: 'Print prep',
  5: 'Parts & colours',
  6: 'Export',
}
const PANELS: Record<Step, () => React.JSX.Element> = {
  1: SegmentPanel,
  2: PreprocessPanel,
  3: GeneratePanel,
  4: PrepPanel,
  5: PartsPanel,
  6: ExportPanel,
}

export default function App() {
  const step = useStore((s) => s.step)
  const Panel = PANELS[step]
  return (
    <div className="app">
      <header>
        <h1>img2print</h1>
        <span className="sub">photo to multi-colour print</span>
        <SaveToggle />
        <GpuChip />
      </header>
      <Stepper />
      <main>
        <Viewport />
      </main>
      <aside>
        <h2>{TITLES[step]}</h2>
        <Panel />
      </aside>
      <Toasts />
    </div>
  )
}

function Stepper() {
  const s = useStore()
  const front = !!s.views.front.seg
  const segd = VIEWS.filter((v) => s.views[v].seg)
  const preDone = front && (s.preOpts.mode === 'none' || segd.every((v) => s.views[v].pre)) // "None" counts as done
  const output: Record<Step, boolean> = {
    1: front, 2: preDone, 3: !!s.raw, 4: !!s.print, 5: !!s.parts, 6: false,
  }
  const open: Record<Step, boolean> = {
    1: true, 2: front, 3: preDone, 4: !!s.raw, 5: !!s.print, 6: !!s.parts,
  }
  return (
    <nav className="stepper">
      <ol>
        {STEPS.map((k) => {
          const state = s.busy === k ? 'running' : output[k] ? (s.stale[k] ? 'stale' : 'done') : ''
          return (
            <li key={k}>
              <button
                id={`step-${k}`}
                className={`${k === s.step ? 'active' : ''} ${state}`}
                disabled={!open[k]}
                onClick={() => s.set({ step: k })}
              >
                <span className="num">{k}</span>
                <span className="label">{TITLES[k]}</span>
                {state && <span className={`badge ${state}`}>{state}</span>}
              </button>
            </li>
          )
        })}
      </ol>
    </nav>
  )
}

function SaveToggle() {
  const { saveOutputs, runId, runDir, set } = useStore()
  return (
    <div className="save">
      <label>
        <input
          id="save-outputs"
          type="checkbox"
          checked={saveOutputs}
          onChange={(e) => set({ saveOutputs: e.target.checked })}
        />
        Save outputs to server folder
      </label>
      {saveOutputs && <code title="run folder">{runDir ?? `run ${runId}`}</code>}
    </div>
  )
}

function GpuChip() {
  const busy = useStore((s) => s.busy)
  const [st, setSt] = useState<ModelsStatus | null | 'offline'>(null)
  useEffect(() => {
    let live = true
    const poll = () =>
      api.status().then(
        (r) => live && setSt(r),
        () => live && setSt('offline'),
      )
    poll()
    const t = setInterval(poll, 5000)
    return () => {
      live = false
      clearInterval(t)
    }
  }, [])
  if (st === null) return <span className="chip">GPU …</span>
  if (st === 'offline') return <span className="chip bad">API offline</span>
  const loaded = st.models.filter((m) => m.loaded).map((m) => m.name)
  const vram = st.vram.available ? `${st.vram.allocated_gb} / ${st.vram.total_gb} GB` : 'no CUDA'
  return (
    <span className={`chip ${busy ? 'busy' : 'ok'}`} title={loaded.join(', ') || 'no models loaded'}>
      GPU {busy ? 'busy' : 'idle'} · {vram} · {loaded.length} loaded
    </span>
  )
}

function Toasts() {
  const { toasts, dismiss } = useStore()
  return (
    <div className="toasts" role="alert">
      {toasts.map((t) => (
        <div key={t.id} className="toast">
          <div>
            <strong>{t.code === 'gpu_oom' ? 'GPU out of memory' : 'Error'}</strong>
            <p>{t.message}</p>
            {t.code === 'gpu_oom' && (
              <p className="hint">
                Unload the models to free VRAM, then retry; or lower the resolution or face count.{' '}
                <button onClick={() => api.unload().then(() => dismiss(t.id))}>Unload models</button>
              </p>
            )}
          </div>
          <button className="x" aria-label="Dismiss" onClick={() => dismiss(t.id)}>
            ×
          </button>
        </div>
      ))}
    </div>
  )
}
