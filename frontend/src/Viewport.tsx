import { Dropzone, SegmentCanvas } from './SegmentCanvas'
import { Scene } from './Scene'
import { PreprocessView } from './steps/Preprocess'
import { useStore } from './store'

export function Viewport() {
  const s = useStore()
  if (s.step === 1) return s.image ? <SegmentCanvas /> : <Dropzone />
  if (s.step === 2) return <PreprocessView />
  // the latest artefact this step can show, and the step that made it
  const shown =
    s.step === 3
      ? s.raw && ([3, 'raw'] as const)
      : s.step === 4
        ? (s.print && ([4, 'print'] as const)) || (s.raw && ([3, 'raw'] as const))
        : (s.parts && ([5, 'parts'] as const)) || (s.print && ([4, 'parts'] as const))
  if (!shown)
    return (
      <div className="empty">
        {s.step === 3 && s.seg && <img className="cutout" src={s.genInput()?.asset.url} alt="generate input" />}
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
