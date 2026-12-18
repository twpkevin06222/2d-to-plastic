import { useStore } from './store'
import type { Step } from './stale'

export function ProgressBar({ step }: { step: Step }) {
  const { busy, progress } = useStore()
  if (busy !== step) return null
  const pct = progress ? Math.round(progress.pct * 100) : null
  return (
    <div className="progress" role="progressbar" aria-valuenow={pct ?? undefined}>
      <div className={pct === null ? 'bar indeterminate' : 'bar'} style={{ width: `${pct ?? 100}%` }} />
      <span>{progress ? `${progress.msg} ${pct}%` : 'working…'}</span>
    </div>
  )
}

export function NumberField(props: {
  id: string
  label: string
  value: number | null
  step?: number
  min?: number
  unit?: string
  placeholder?: string
  hint?: string
  onChange: (v: number | null) => void
}) {
  return (
    <label className="field" htmlFor={props.id}>
      <span>{props.label}</span>
      <span className="input-unit">
        <input
          id={props.id}
          type="number"
          inputMode="decimal"
          step={props.step ?? 1}
          min={props.min}
          placeholder={props.placeholder}
          aria-describedby={props.hint && `${props.id}-hint`}
          value={props.value ?? ''}
          onChange={(e) => props.onChange(e.target.value === '' ? null : Number(e.target.value))}
        />
        {props.unit && <em>{props.unit}</em>}
      </span>
      {props.hint && <small id={`${props.id}-hint`} className="note">{props.hint}</small>}
    </label>
  )
}

export function StaleNote({ step }: { step: Step }) {
  const stale = useStore((s) => s.stale[step])
  return stale ? (
    <p className="stale-note">An earlier step changed; this result is stale. Run it again.</p>
  ) : null
}
