import { checklist } from '../report'
import { useStore } from '../store'
import { NumberField, ProgressBar, StaleNote } from '../ui'

export function PrepPanel() {
  const { prepOpts: o, report, busy, set, runPrep, print } = useStore()
  const patch = (p: Partial<typeof o>) => set({ prepOpts: { ...o, ...p } })
  return (
    <>
      <section>
        <NumberField id="prep-height" label="Target height" unit="mm" value={o.target_height_mm} min={1} onChange={(v) => patch({ target_height_mm: v ?? 80 })} />
        <NumberField id="prep-base" label="Flat base cut" unit="mm" value={o.base_cut_mm} step={0.5} min={0} hint="Slices this much off the bottom and caps it flat, so the model sits firmly on the plate. 0 = off; 1–3 mm is usually enough. Needs a watertight mesh." onChange={(v) => patch({ base_cut_mm: v ?? 0 })} />
        <NumberField id="prep-nozzle" label="Nozzle" unit="mm" value={o.nozzle_mm} step={0.1} min={0.1} hint="Your printer's nozzle. Only used by the report: walls thinner than 2 × nozzle are flagged as thin." onChange={(v) => patch({ nozzle_mm: v ?? 0.4 })} />
        <NumberField id="prep-faces" label="Target faces" value={o.target_faces} step={10000} min={1000} hint="Most triangles to keep; larger meshes are simplified to this. 300k is finer than FDM can print; 100–200k is plenty for small prints." onChange={(v) => patch({ target_faces: v ?? 300000 })} />
        <NumberField id="prep-smooth" label="Smoothing passes" value={o.smooth_iterations} min={0} onChange={(v) => patch({ smooth_iterations: v ?? 0 })} />
        <button id="run-prep" className="primary" disabled={!!busy} onClick={runPrep}>
          {print ? 'Prepare again' : 'Prepare for print'}
        </button>
        <ProgressBar step={4} />
      </section>
      {report && (
        <section>
          <StaleNote step={4} />
          <h3>Printability</h3>
          <ul className="checklist">
            {checklist(report).map(([level, name, detail], i) => (
              <li key={i} className={level}>
                <span className="dot" aria-label={level} />
                <div>
                  <strong>{name}</strong>
                  <span>{detail}</span>
                </div>
              </li>
            ))}
          </ul>
          <dl className="facts">
            <dt>Volume</dt>
            <dd>{report.volume_cm3 ?? '–'} cm³</dd>
            <dt>Faces</dt>
            <dd>
              {report.faces_before.toLocaleString()} → {report.faces_after.toLocaleString()}
            </dd>
          </dl>
          <button className="primary" onClick={() => set({ step: 5 })}>
            Next: parts & colours
          </button>
        </section>
      )}
    </>
  )
}
