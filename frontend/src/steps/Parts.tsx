import { BAMBU_PLA_BASIC, HEX, MAX_FILAMENTS } from '../filaments'
import { useStore } from '../store'
import { NumberField, ProgressBar, StaleNote } from '../ui'

export function PartsPanel() {
  const s = useStore()
  const { partInfo, selected, palette, colorMap, busy, set } = s
  const toggle = (id: number, add: boolean) =>
    set({ selected: add ? (selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]) : [id] })
  return (
    <>
      <section>
        <div className="row">
          <NumberField
            id="n-parts"
            label="Parts"
            placeholder="auto"
            value={s.nParts}
            min={2}
            onChange={(v) => set({ nParts: v })}
          />
          <button id="auto-split" className="primary" disabled={!!busy} onClick={() => s.runParts()}>
            Auto-split
          </button>
        </div>
        <p className="note">Empty: P3-SAM picks the parts. A number: PartField clusters into that many.</p>
        <h3>Tool</h3>
        <div className="segmented" role="radiogroup" aria-label="Viewport tool">
          {(['select', 'click'] as const).map((t) => (
            <button
              key={t}
              role="radio"
              aria-checked={s.tool === t}
              className={s.tool === t ? 'on' : ''}
              onClick={() => set({ tool: t })}
            >
              {t === 'select' ? 'Select parts' : 'Add part by click'}
            </button>
          ))}
        </div>
        {s.tool === 'click' && (
          <label className="field" htmlFor="granularity">
            <span>Part size</span>
            <select
              id="granularity"
              value={s.granularity ?? ''}
              onChange={(e) => set({ granularity: (e.target.value || null) as typeof s.granularity })}
            >
              <option value="">best guess</option>
              <option value="small">small</option>
              <option value="medium">medium</option>
              <option value="large">large</option>
            </select>
          </label>
        )}
        <p className="note">
          {s.tool === 'select'
            ? 'Click a part to select it, shift-click to add more.'
            : 'Click the model: the part under the cursor becomes a new part.'}
        </p>
        <ProgressBar step={5} />
      </section>
      {partInfo.length > 0 && (
        <section>
          <StaleNote step={5} />
          <h3>Parts</h3>
          <ul className="parts">
            {partInfo.map((p) => (
              <li
                key={p.color}
                className={`${selected.includes(p.id) ? 'on' : ''} ${s.hovered === p.id ? 'hover' : ''}`}
                onMouseEnter={() => set({ hovered: p.id })}
                onMouseLeave={() => set({ hovered: null })}
              >
                <button onClick={(e) => toggle(p.id, e.shiftKey || e.metaKey || e.ctrlKey)}>
                  <span className="swatch" style={{ background: palette[colorMap[p.color] ?? 0] }} />
                  <span className="name">Part {p.id + 1}</span>
                  <span className="meta">
                    F{(colorMap[p.color] ?? 0) + 1} · {p.faces.toLocaleString()} faces
                    {p.thin && ' · thin'}
                    {!p.valid_volume && ' · not solid'}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <div className="row">
            <button id="merge" disabled={selected.length < 2 || !!busy} onClick={s.mergeSelected}>
              Merge {selected.length > 1 ? selected.length : ''} selected
            </button>
            <button className="link" onClick={() => set({ selected: partInfo.map((p) => p.id) })}>
              Select all
            </button>
          </div>
        </section>
      )}
      <Palette />
      {partInfo.length > 0 && (
        <button className="primary" onClick={() => set({ step: 6 })}>
          Next: export
        </button>
      )}
    </>
  )
}

function Palette() {
  const { palette, selected, colorMap, partInfo, setPalette, assign } = useStore()
  const used = new Set(partInfo.map((p) => colorMap[p.color]))
  const edit = (i: number, hex: string) => setPalette(palette.map((c, j) => (j === i ? hex.toUpperCase() : c)))
  return (
    <section>
      <h3>Filaments</h3>
      <p className="note">
        {selected.length ? `Pick a filament for ${selected.length} selected part(s).` : 'Select parts, then pick a filament.'}
      </p>
      <ol className="palette">
        {palette.map((c, i) => (
          <li key={i} className={used.has(i) ? 'used' : ''}>
            <button
              className="swatch big"
              style={{ background: c }}
              aria-label={`Use filament ${i + 1} (${c})`}
              onClick={() => selected.length && assign(selected, i)}
            />
            <span>F{i + 1}</span>
            <input
              id={`filament-${i}`}
              aria-label={`Filament ${i + 1} colour`}
              type="color"
              value={c}
              onChange={(e) => edit(i, e.target.value)}
            />
            <input
              className="hex"
              aria-label={`Filament ${i + 1} hex`}
              defaultValue={c}
              key={c}
              maxLength={7}
              onBlur={(e) => (HEX.test(e.target.value) ? edit(i, e.target.value) : (e.target.value = c))}
              onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
            />
          </li>
        ))}
      </ol>
      <div className="row">
        <button
          disabled={palette.length >= MAX_FILAMENTS}
          onClick={() => setPalette([...palette, BAMBU_PLA_BASIC.find((c) => !palette.includes(c)) ?? '#808080'])}
        >
          Add filament
        </button>
        <button disabled={palette.length <= 1} onClick={() => setPalette(palette.slice(0, -1))}>
          Remove last
        </button>
      </div>
    </section>
  )
}
