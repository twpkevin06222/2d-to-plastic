import { AMS_SLOTS, filamentSlots } from '../filaments'
import { partColors, useStore } from '../store'
import { ProgressBar, StaleNote } from '../ui'

const FORMATS = [
  ['bambu_3mf', 'Bambu 3MF', 'parts as one object, filaments assigned'],
  ['3mf', 'Plain 3MF', 'any slicer; colours as materials'],
  ['stl', 'STL', 'one mesh, no colour'],
] as const

function download(blob: Blob, filename: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

export function ExportPanel() {
  const s = useStore()
  const slots = filamentSlots(partColors(s))
  const n = slots.slotColors.length
  return (
    <>
      <section>
        <h3>Format</h3>
        <div className="formats" role="radiogroup" aria-label="Format">
          {FORMATS.map(([f, name, note]) => (
            <label key={f} className={s.fmt === f ? 'on' : ''}>
              <input
                type="radio"
                name="fmt"
                id={`fmt-${f}`}
                checked={s.fmt === f}
                onChange={() => s.set({ fmt: f })}
              />
              <strong>{name}</strong>
              <span>{note}</span>
            </label>
          ))}
        </div>
      </section>
      {s.fmt !== 'stl' && (
        <section>
          <h3>Filament slots</h3>
          <table className="slots">
            <thead>
              <tr>
                <th>Slot</th>
                <th>Colour</th>
                <th>Parts</th>
              </tr>
            </thead>
            <tbody>
              {slots.slotColors.map((c, i) => (
                <tr key={c}>
                  <td>{i + 1}</td>
                  <td>
                    <span className="swatch" style={{ background: c }} /> {c}
                  </td>
                  <td>{slots.slotParts[i].map((p) => p + 1).join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {n > AMS_SLOTS && (
            <p className="warn-note">
              {n} colours: more than one AMS holds ({AMS_SLOTS} slots). Give some parts the same filament, or use more
              AMS units.
            </p>
          )}
        </section>
      )}
      <section>
        <StaleNote step={5} />
        <button
          id="download"
          className="primary"
          disabled={!!s.busy}
          onClick={async () => {
            const r = await s.runExport()
            if (r) download(r.blob, r.filename)
          }}
        >
          Download {FORMATS.find((f) => f[0] === s.fmt)![1]}
        </button>
        <ProgressBar step={6} />
        {s.exportWarnings.map((w) => (
          <p key={w} className="warn-note">
            {w}
          </p>
        ))}
      </section>
    </>
  )
}
