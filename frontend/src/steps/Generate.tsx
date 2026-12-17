import { autoGenerator, GENERATOR_LABEL, randomSeed, useStore, VIEWS, type Generator, type ViewName } from '../store'
import { NumberField, ProgressBar, StaleNote } from '../ui'
import { ConsistencyPanel } from './Views'

/** Time and peak VRAM per octree resolution, 3 views, 50 steps (docs/compat.md). */
const OCTREE_HINT: Record<256 | 380 | 512, string> = {
  256: '256: coarse, ~15 s, 5.5 GB',
  380: '380: default, ~23 s, 5.7 GB',
  512: '512: detail, ~40 s, 6.6 GB',
}

export function GeneratePanel() {
  const s = useStore()
  const { genOpts: o, generator, include, raw, rawMeta, busy, views, useCutout, maskEdit, set, runGenerate, setUseCutout } = s
  const inputs = s.genInputs()
  const used = VIEWS.filter((v) => inputs[v])
  const auto = autoGenerator(used)
  const model = generator === 'auto' ? auto.pick : generator
  const segd = VIEWS.filter((v) => views[v].seg)
  const anyPre = segd.some((v) => views[v].pre)
  const odd = s.preMismatch()
  const patch = (p: Partial<typeof o>) => set({ genOpts: { ...o, ...p } })
  const blocked = generator === 'direct3d_s2' && used.length > 1
  return (
    <>
      <section>
        <div className="strip">
          {used.map((v) => (
            <figure key={v}>
              <img src={inputs[v]!.asset.url} alt={`${v} generate input`} />
              <figcaption>{v}</figcaption>
            </figure>
          ))}
        </div>
        <span id="gen-input-label" className="note">
          Input: {inputs.front?.variant === 'cutout' ? 'original cutout' : 'colour removed, shading kept'}
          {inputs.front?.variant === 'shading_model' && ' (model)'}
        </span>
        {segd.length > 1 && (
          <fieldset className="include">
            <legend>Views in this run</legend>
            {segd.map((v: ViewName) => (
              <label key={v} className="check">
                <input
                  id={`include-${v}`}
                  type="checkbox"
                  checked={v === 'front' || include[v]}
                  disabled={v === 'front'}
                  onChange={(e) => set({ include: { ...include, [v]: e.target.checked } })}
                />
                {v}
              </label>
            ))}
          </fieldset>
        )}
        {anyPre && (
          <label className="check">
            <input id="use-cutout" type="checkbox" checked={useCutout} onChange={(e) => setUseCutout(e.target.checked)} />
            Use the original cutouts instead
          </label>
        )}
        {odd.length > 0 && (
          <p className="warn-note">Views were preprocessed differently ({odd.join(', ')}): rerun Preprocess.</p>
        )}
        {maskEdit?.dirty && (
          <p className="warn-note">Your mask edits are not applied: this uses the cutout without them.</p>
        )}
        <label className="field" htmlFor="gen-generator">
          <span>Generator</span>
          <select id="gen-generator" value={generator} onChange={(e) => set({ generator: e.target.value as Generator })}>
            <option value="auto">Auto ({auto.why})</option>
            <option value="direct3d_s2">{GENERATOR_LABEL.direct3d_s2} (one view)</option>
            <option value="hunyuan3d_2mv">{GENERATOR_LABEL.hunyuan3d_2mv}</option>
          </select>
        </label>
        {blocked && <p className="warn-note">Direct3D-S2 takes the front view only: untick the other views.</p>}
        {model === 'direct3d_s2' ? (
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
        ) : (
          <label className="field" htmlFor="gen-octree">
            <span>Octree resolution</span>
            <select
              id="gen-octree"
              value={o.octree_resolution}
              onChange={(e) => patch({ octree_resolution: Number(e.target.value) as 256 | 380 | 512 })}
            >
              {([256, 380, 512] as const).map((r) => (
                <option key={r} value={r}>{OCTREE_HINT[r]}</option>
              ))}
            </select>
          </label>
        )}
        <NumberField id="gen-steps" label="Steps" value={o.steps} min={1} onChange={(v) => patch({ steps: v ?? 50 })} />
        <NumberField
          id="gen-guidance"
          label="Guidance"
          value={o.guidance}
          step={0.5}
          min={0}
          placeholder={model === 'direct3d_s2' ? '7 (default)' : '5 (default)'}
          onChange={(v) => patch({ guidance: v })}
        />
        <div className="seed">
          <NumberField id="gen-seed" label="Seed" value={o.seed} min={0} onChange={(v) => patch({ seed: v ?? 0 })} />
          <button className="icon" title="Random seed" aria-label="Random seed" onClick={() => patch({ seed: randomSeed() })}>
            ⚄
          </button>
        </div>
        <button id="run-generate" className="primary" disabled={!!busy || blocked || !inputs.front} onClick={() => runGenerate()}>
          {raw ? 'Generate again' : 'Generate'}
        </button>
        {raw && (
          <button id="regenerate-seed" disabled={!!busy || blocked} onClick={() => runGenerate(true)}>
            Regenerate with new seed
          </button>
        )}
        <ProgressBar step={3} />
      </section>
      {raw && rawMeta && (
        <section>
          <StaleNote step={3} />
          <dl className="facts">
            <dt>Generator</dt>
            <dd>{GENERATOR_LABEL[(rawMeta.generator as keyof typeof GENERATOR_LABEL) ?? 'direct3d_s2']}</dd>
            <dt>Views</dt>
            <dd>{((rawMeta.views_used as string[]) ?? ['front']).join(', ')}</dd>
            <dt>Faces</dt>
            <dd>{Number(rawMeta.faces).toLocaleString()}</dd>
            {'seconds' in rawMeta && (
              <>
                <dt>Time</dt>
                <dd>{String(rawMeta.seconds)} s</dd>
              </>
            )}
            <dt>Input</dt>
            <dd>{Object.values((rawMeta.input_variant as Record<string, string>) ?? { front: 'cutout' }).join(', ')}</dd>
            <dt>Seed</dt>
            <dd>{String(rawMeta.seed ?? o.seed)}</dd>
          </dl>
          {((rawMeta.view_warnings as string[]) ?? []).map((w) => (
            <p key={w} className="warn-note">{w}</p>
          ))}
          <button className="primary" onClick={() => set({ step: 4 })}>
            Next: print prep
          </button>
        </section>
      )}
      <ConsistencyPanel />
    </>
  )
}
