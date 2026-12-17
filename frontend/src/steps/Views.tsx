import { useStore, VIEWS, type ViewName } from '../store'

const TITLE: Record<ViewName, string> = { front: 'Front', left: 'Left', back: 'Back', right: 'Right' }
/** Camera yaw around the object, seen from above, degrees: the backend's VIEW_YAW
 * (adapters/hunyuan3d_2mv.py, docs/compat.md). 0 = the front photo's camera. */
const VIEW_YAW: Record<ViewName, number> = { front: 0, left: 90, back: 180, right: -90 }
const VIEW_HINT: Record<ViewName, string> = {
  front: 'Required. Face the object: the side you think of as its front.',
  left: 'Walk a quarter turn to your right: you see the object’s own left side (a dog’s left flank).',
  back: 'Half a turn round: the object’s back.',
  right: 'Walk a quarter turn to your left: the object’s own right side.',
}

/** Tabs for the four views, with whether each has a photo / cutout. */
export function ViewTabs() {
  const { views, active, switchView, busy } = useStore()
  return (
    <div className="segmented view-tabs" role="tablist" aria-label="View">
      {VIEWS.map((v) => {
        const st = views[v].seg ? 'cut out' : views[v].image ? 'photo' : v === 'front' ? 'required' : 'optional'
        return (
          <button
            key={v}
            id={`view-${v}`}
            role="tab"
            aria-selected={active === v}
            className={active === v ? 'on' : ''}
            disabled={!!busy}
            onClick={() => switchView(v)}
          >
            {TITLE[v]}
            <small className={views[v].seg ? 'ok' : ''}>{st}</small>
          </button>
        )
      })}
    </div>
  )
}

/** What to photograph for the active view, with a top-down map of the camera positions. */
export function ViewHint() {
  const active = useStore((s) => s.active)
  const pos = (v: ViewName) => {
    const t = (VIEW_YAW[v] * Math.PI) / 180
    return [50 + 36 * Math.sin(t), 50 + 36 * Math.cos(t)] // seen from above, front camera at the bottom
  }
  return (
    <div className="view-hint">
      <svg viewBox="0 0 100 100" width="96" height="96" role="img" aria-label="Camera positions seen from above">
        <circle cx="50" cy="50" r="12" className="object" />
        <path d="M50 50 L50 62" className="facing" />
        {VIEWS.map((v) => {
          const [x, y] = pos(v)
          return (
            <g key={v} className={v === active ? 'cam on' : 'cam'}>
              <circle cx={x} cy={y} r="6" />
              <text x={x} y={y + (y > 50 ? 13 : y < 50 ? -8 : 2.5)} dx={x > 60 ? 8 : x < 40 ? -8 : 0}
                textAnchor={x > 60 ? 'start' : x < 40 ? 'end' : 'middle'}>
                {TITLE[v][0]}
              </text>
            </g>
          )
        })}
      </svg>
      <p className="note">
        <strong>{TITLE[active]}:</strong> {VIEW_HINT[active]}
      </p>
    </div>
  )
}

/** All cutouts side by side at the same height, to compare pose and framing. */
export function CutoutStrip() {
  const { views, viewWarnings, switchView } = useStore()
  const shown = VIEWS.filter((v) => views[v].seg)
  if (shown.length < 2) return null
  return (
    <section>
      <h3>Views</h3>
      <div className="strip">
        {shown.map((v) => (
          <button key={v} title={`Edit the ${v} view`} onClick={() => switchView(v)}>
            <img src={views[v].seg!.cutout.url} alt={`${v} cutout`} />
            <span>{TITLE[v]}</span>
          </button>
        ))}
      </div>
      {viewWarnings.map((w) => (
        <p key={w} className="warn-note">{w}</p>
      ))}
    </section>
  )
}

export function CaptureTips() {
  return (
    <details className="tips">
      <summary>Capture tips for several views</summary>
      <ul>
        <li>Same pose in every view: the object must not move between photos.</li>
        <li>Camera level, at the object’s mid-height.</li>
        <li>Same distance each time, about a quarter turn (90°) apart.</li>
        <li>Step back and zoom in rather than shooting close (less perspective).</li>
        <li>Even, soft lighting; avoid hard shadows.</li>
      </ul>
    </details>
  )
}

/** Preprocessed images of all views, and a warning when they were processed differently. */
export function PreStrip() {
  const { views, preOpts, preMismatch } = useStore()
  const shown = VIEWS.filter((v) => views[v].seg)
  if (shown.length < 2 || preOpts.mode === 'none') return null
  const odd = preMismatch()
  return (
    <section>
      <h3>All views</h3>
      <div className="strip">
        {shown.map((v) => (
          <figure key={v}>
            <img src={(views[v].pre?.image ?? views[v].seg!.cutout).url} alt={`${v} preprocessed`} />
            <figcaption>{TITLE[v]}{views[v].pre ? '' : ' (not yet)'}</figcaption>
          </figure>
        ))}
      </div>
      {odd.length > 0 && (
        <p className="warn-note">
          {odd.map((v) => TITLE[v]).join(', ')}: processed differently from the other views (or
          not yet). Every view should get the same preprocessing.
        </p>
      )}
    </section>
  )
}

/** The generated mesh's silhouette against each view's mask. */
export function ConsistencyPanel() {
  const { consistency: c, busy, swapSides, runGenerate } = useStore()
  if (!c) return null
  const fix = async () => {
    swapSides()
    await runGenerate()
  }
  return (
    <section>
      <h3>
        View check <span className={`chip verdict ${c.verdict}`}>{c.verdict}</span>
      </h3>
      <p className="note">Mask only: blue. Mesh only: orange. Both: grey.</p>
      <div className="strip">
        {VIEWS.filter((v) => c.views[v]).map((v) => {
          const r = c.views[v]!
          return (
            <figure key={v}>
              <img src={`data:image/png;base64,${r.overlay_png}`} alt={`${v} silhouette overlay`} />
              <figcaption>
                {TITLE[v]} <span className={`chip verdict ${r.verdict}`}>IoU {r.iou.toFixed(2)}</span>
              </figcaption>
            </figure>
          )
        })}
      </div>
      {c.hint && (
        <div className="warn-note">
          <p>{c.hint}.</p>
          <button id="swap-sides" disabled={!!busy} onClick={fix}>
            Swap left / right and regenerate
          </button>
        </div>
      )}
    </section>
  )
}
