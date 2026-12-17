import { randomSeed, useStore } from '../store'
import { NumberField, ProgressBar, StaleNote } from '../ui'

export function GeneratePanel() {
  const { genOpts: o, raw, rawMeta, busy, pre, useCutout, maskEdit, set, runGenerate, genInput, setUseCutout } = useStore()
  const input = genInput()
  const patch = (p: Partial<typeof o>) => set({ genOpts: { ...o, ...p } })
  return (
    <>
      <section>
        <div className="gen-input">
          <img className="cutout small" src={input?.asset.url} alt="generate input" />
          <span id="gen-input-label">
            Input: {input?.variant === 'cutout' ? 'original cutout' : 'colour removed, shading kept'}
            {input?.variant === 'shading_model' && ' (model)'}
          </span>
        </div>
        {pre && (
          <label className="check">
            <input id="use-cutout" type="checkbox" checked={useCutout} onChange={(e) => setUseCutout(e.target.checked)} />
            Use the original cutout instead (A/B)
          </label>
        )}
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
        <ProgressBar step={3} />
      </section>
      {raw && rawMeta && (
        <section>
          <StaleNote step={3} />
          <dl className="facts">
            <dt>Faces</dt>
            <dd>{Number(rawMeta.faces).toLocaleString()}</dd>
            {'seconds' in rawMeta && (
              <>
                <dt>Time</dt>
                <dd>{String(rawMeta.seconds)} s</dd>
              </>
            )}
            <dt>Input</dt>
            <dd>{String(rawMeta.input_variant ?? 'cutout')}</dd>
            <dt>Seed</dt>
            <dd>{String(rawMeta.seed ?? o.seed)}</dd>
          </dl>
          <button className="primary" onClick={() => set({ step: 4 })}>
            Next: print prep
          </button>
        </section>
      )}
    </>
  )
}
