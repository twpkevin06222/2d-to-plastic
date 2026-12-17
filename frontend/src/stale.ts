export type Step = 1 | 2 | 3 | 4 | 5 | 6
export const STEPS: Step[] = [1, 2, 3, 4, 5, 6]
export type Stale = Record<Step, boolean>

export const FRESH: Stale = { 1: false, 2: false, 3: false, 4: false, 5: false, 6: false }

/** Step `step` has just produced a new result: every later step is now stale; the step itself
 * is stale only if it was computed from a stale input. */
export function complete(stale: Stale, step: Step): Stale {
  const next = { ...stale }
  next[step] = STEPS.some((s) => s < step && stale[s])
  for (const s of STEPS) if (s > step) next[s] = true
  return next
}
