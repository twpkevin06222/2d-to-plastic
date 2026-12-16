import { Dropzone, SegmentCanvas } from './SegmentCanvas'
import { Scene } from './Scene'
import { useStore } from './store'

export function Viewport() {
  const s = useStore()
  if (s.step === 1) return s.image ? <SegmentCanvas /> : <Dropzone />
  // the latest artefact this step can show, and the step that made it
  const shown =
    s.step === 2
      ? s.raw && ([2, 'raw'] as const)
      : s.step === 3
        ? (s.print && ([3, 'print'] as const)) || (s.raw && ([2, 'raw'] as const))
        : (s.parts && ([4, 'parts'] as const)) || (s.print && ([3, 'parts'] as const))
  if (!shown)
    return (
      <div className="empty">
        {s.step === 2 && s.seg && <img className="cutout" src={s.seg.cutout.url} alt="cutout" />}
        <p>Run this step to see the result here.</p>
      </div>
    )
  const [from, kind] = shown
  return (
    <div className="scene">
      <Scene kind={kind} />
      {s.stale[from] && <span className="stale-flag">stale</span>}
    </div>
  )
}
