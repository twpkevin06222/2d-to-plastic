import { useStore, type PromptMode } from '../store'
import { ProgressBar } from '../ui'

const MODES: [PromptMode, string][] = [
  ['auto', 'Auto'],
  ['text', 'Text'],
  ['points', 'Clicks'],
  ['box', 'Box'],
]

export function SegmentPanel() {
  const { image, seg, prompt, busy, stale, set, setImage, runSegment } = useStore()
  const ready =
    !!image &&
    !busy &&
    (prompt.mode !== 'text' || !!prompt.text.trim()) &&
    (prompt.mode !== 'points' || prompt.points.some((p) => p[2] === 1)) &&
    (prompt.mode !== 'box' || !!prompt.box)
  return (
    <>
      <section>
        <label className="file-button">
          <input
            id="image-pick"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={(e) => e.target.files?.[0] && setImage(e.target.files[0])}
          />
          {image ? 'Choose another image' : 'Choose image'}
        </label>
      </section>
      <section>
        <h3>Prompt</h3>
        <div className="segmented" role="radiogroup" aria-label="Prompt type">
          {MODES.map(([m, label]) => (
            <button
              key={m}
              role="radio"
              aria-checked={prompt.mode === m}
              className={prompt.mode === m ? 'on' : ''}
              onClick={() => set({ prompt: { ...prompt, mode: m } })}
            >
              {label}
            </button>
          ))}
        </div>
        {prompt.mode === 'auto' && <p className="note">Picks the largest salient object.</p>}
        {prompt.mode === 'text' && (
          <input
            id="prompt-text"
            placeholder="what to cut out, e.g. rubber duck"
            value={prompt.text}
            onChange={(e) => set({ prompt: { ...prompt, text: e.target.value } })}
            onKeyDown={(e) => e.key === 'Enter' && ready && runSegment()}
          />
        )}
        {prompt.mode === 'points' && (
          <div className="row">
            <span className="note">{prompt.points.length} click(s) on the image</span>
            <button className="link" onClick={() => set({ prompt: { ...prompt, points: [] } })}>
              Clear
            </button>
          </div>
        )}
        {prompt.mode === 'box' && (
          <div className="row">
            <span className="note">{prompt.box ? prompt.box.join(', ') : 'Drag on the image'}</span>
            {prompt.box && (
              <button className="link" onClick={() => set({ prompt: { ...prompt, box: null } })}>
                Clear
              </button>
            )}
          </div>
        )}
        <label className="check">
          <input
            id="hard-edge"
            type="checkbox"
            checked={prompt.hardEdge}
            onChange={(e) => set({ prompt: { ...prompt, hardEdge: e.target.checked } })}
          />
          Hard edge
        </label>
        <p className="note">For fur and hair: fewer flaky sheets on the 3D model.</p>
        <button id="run-segment" className="primary" disabled={!ready} onClick={() => runSegment()}>
          {seg ? 'Segment again' : 'Segment'}
        </button>
        <ProgressBar step={1} />
      </section>
      {seg && (
        <section className={stale[1] ? 'is-stale' : ''}>
          <h3>Candidates</h3>
          <div className="candidates">
            {seg.candidates.map((c, i) => (
              <button
                key={c.asset.url}
                className={i === seg.chosen ? 'on' : ''}
                disabled={!!busy}
                title={`Use mask ${i + 1}`}
                onClick={() => runSegment(i)}
              >
                <img src={c.asset.url} alt={`mask ${i + 1}`} />
                <span>{c.score.toFixed(2)}</span>
              </button>
            ))}
          </div>
          <h3>Cutout</h3>
          <img className="cutout" src={seg.cutout.url} alt="cutout" />
          <button id="accept-cutout" className="primary" onClick={() => set({ step: 2 })}>
            Accept cutout
          </button>
        </section>
      )}
    </>
  )
}
