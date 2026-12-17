import { randomSeed, useStore } from '../store'
import { NumberField, ProgressBar, StaleNote } from '../ui'

export function GeneratePanel() {
  const { genOpts: o, raw, rawMeta, busy, seg, maskEdit, set, runGenerate } = useStore()
  const patch = (p: Partial<typeof o>) => set({ genOpts: { ...o, ...p } })
  return (
    <>
      <section>
        <img className="cutout small" src={seg?.cutout.url} alt="input cutout" />
        {maskEdit?.dirty && (
          <p className="warn-note">Your mask edits are not applied: this uses the cutout without them.</p>
        )}
        <label className="field" htmlFor="gen-res">
          <span>Resolution</span>
          <select
            id="gen-res"
            value={o.resolution}
            onChange={(e) => patch({ resolution: Number(e.target.value) as 512 | 1024 })}
          >
            <option value={512}>512 (fast)</option>
            <option value={1024}>1024 (detail)</option>
          </select>
        </label>
        <NumberField id="gen-steps" label="Steps" value={o.steps} min={1} onChange={(v) => patch({ steps: v ?? 50 })} />
        <NumberField
          id="gen-guidance"
          label="Guidance"
          value={o.guidance}
          step={0.5}
          min={0}
          onChange={(v) => patch({ guidance: v ?? 7 })}
        />
        <div className="seed">
          <NumberField id="gen-seed" label="Seed" value={o.seed} min={0} onChange={(v) => patch({ seed: v ?? 0 })} />
          <button className="icon" title="Random seed" aria-label="Random seed" onClick={() => patch({ seed: randomSeed() })}>
            ⚄
          </button>
        </div>
        <button id="run-generate" className="primary" disabled={!!busy} onClick={() => runGenerate()}>
          {raw ? 'Generate again' : 'Generate'}
        </button>
        {raw && (
          <button id="regenerate-seed" disabled={!!busy} onClick={() => runGenerate(true)}>
            Regenerate with new seed
          </button>
        )}
        <ProgressBar step={2} />
      </section>
      {raw && rawMeta && (
        <section>
          <StaleNote step={2} />
          <dl className="facts">
            <dt>Faces</dt>
            <dd>{Number(rawMeta.faces).toLocaleString()}</dd>
            {'seconds' in rawMeta && (
              <>
                <dt>Time</dt>
                <dd>{String(rawMeta.seconds)} s</dd>
              </>
            )}
            <dt>Seed</dt>
            <dd>{String(rawMeta.seed ?? o.seed)}</dd>
          </dl>
          <button className="primary" onClick={() => set({ step: 3 })}>
            Next: print prep
          </button>
        </section>
      )}
    </>
  )
}
