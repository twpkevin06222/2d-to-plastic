import { useStore, type MaskTool, type PromptMode } from '../store'
import { NumberField, ProgressBar } from '../ui'
import { CaptureTips, CutoutStrip, ViewHint, ViewTabs } from './Views'

const TOOLS: [MaskTool, string][] = [
  ['view', 'View'],
  ['brush', 'Brush'],
  ['erase', 'Eraser'],
]

const MODES: [PromptMode, string][] = [
  ['auto', 'Auto'],
  ['text', 'Text'],
  ['points', 'Clicks'],
  ['box', 'Box'],
]

export function SegmentPanel() {
  const { image, seg, prompt, busy, stale, active, set, setImage, runSegment, copyPromptToAll } = useStore()
  const ready =
    !!image &&
    !busy &&
    (prompt.mode !== 'text' || !!prompt.text.trim()) &&
    (prompt.mode !== 'points' || prompt.points.some((p) => p[2] === 1)) &&
    (prompt.mode !== 'box' || !!prompt.box)
  return (
    <>
      <section>
        <ViewTabs />
        <ViewHint />
        <CaptureTips />
      </section>
      <section>
        <label className="file-button">
          <input
            id="image-pick"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={(e) => e.target.files?.[0] && setImage(e.target.files[0])}
          />
          {image ? `Choose another ${active} photo` : `Choose the ${active} photo`}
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
        {prompt.mode === 'text' && (
          <button id="copy-prompt" className="link" disabled={!prompt.text.trim()} onClick={copyPromptToAll}>
            Copy prompt to all views
          </button>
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
          <MaskEditor />
          <h3>Cutout</h3>
          <img className="cutout" src={seg.cutout.url} alt="cutout" />
          <button id="accept-cutout" className="primary" onClick={() => set({ step: 2 })}>
            Accept cutout{active === 'front' ? '' : 's'}
          </button>
        </section>
      )}
      <CutoutStrip />
    </>
  )
}

function MaskEditor() {
  const { maskEdit, maskTool, brushPx, growPx, maskOpacity, maskOpts, busy, set } = useStore()
  const { growMask, undoMask, redoMask, resetMask, loadMask, applyMaskEdits } = useStore()
  const opt = (key: keyof typeof maskOpts, label: string) => (
    <label className="check">
      <input
        id={`mask-${key}`}
        type="checkbox"
        checked={maskOpts[key]}
        onChange={(e) => set({ maskOpts: { ...maskOpts, [key]: e.target.checked } })}
      />
      {label}
    </label>
  )
  if (!maskEdit) return null
  return (
    <>
      <h3>Edit mask</h3>
      <div className="segmented" role="radiogroup" aria-label="Mask tool">
        {TOOLS.map(([t, label]) => (
          <button
            key={t}
            id={`tool-${t}`}
            role="radio"
            aria-checked={maskTool === t}
            className={maskTool === t ? 'on' : ''}
            onClick={() => set({ maskTool: t })}
          >
            {label}
          </button>
        ))}
      </div>
      {maskTool !== 'view' && (
        <label className="field" htmlFor="brush-size">
          <span>Brush size: {brushPx} px</span>
          <input
            id="brush-size"
            type="range"
            min={4}
            max={200}
            value={brushPx}
            onChange={(e) => set({ brushPx: Number(e.target.value) })}
          />
        </label>
      )}
      <label className="field" htmlFor="mask-opacity">
        <span>Overlay opacity: {Math.round(maskOpacity * 100)} %</span>
        <input
          id="mask-opacity"
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={maskOpacity}
          onChange={(e) => set({ maskOpacity: Number(e.target.value) })}
        />
      </label>
      <div className="row">
        <NumberField
          id="grow-px"
          label="Grow / shrink by"
          unit="px"
          min={1}
          value={growPx}
          onChange={(v) => set({ growPx: v ?? 10 })}
        />
        <button id="grow" disabled={!!busy || !growPx} onClick={() => growMask(growPx)}>
          Grow
        </button>
        <button id="shrink" disabled={!!busy || !growPx} onClick={() => growMask(-growPx)}>
          Shrink
        </button>
      </div>
      <div className="row">
        <button id="undo-mask" disabled={!maskEdit.undo.length} onClick={undoMask} title="Ctrl+Z">
          Undo
        </button>
        <button id="redo-mask" disabled={!maskEdit.redo.length} onClick={redoMask} title="Ctrl+Y">
          Redo
        </button>
        <button id="discard-mask" disabled={!maskEdit.dirty} onClick={() => loadMask()}>
          Discard edits
        </button>
        <button id="reset-mask" onClick={resetMask}>
          Reset to model mask
        </button>
      </div>
      {opt('keep_largest', 'Keep the largest piece only')}
      {opt('fill_small_holes', 'Fill small holes')}
      {opt('matte_edge', 'Refine the edge with matting (GPU)')}
      <button id="apply-mask" className="primary" disabled={!!busy} onClick={applyMaskEdits}>
        Apply mask
      </button>
      {maskEdit.dirty && <p className="note">The cutout below does not include these edits until you apply them.</p>}
    </>
  )
}
