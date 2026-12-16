import type { Report } from './api'

export const PLATE_MM = 256

type Level = 'ok' | 'warn' | 'bad'

/** The printability report as a checklist. */
export function checklist(r: Report): [Level, string, string][] {
  const [x, y, z] = r.bbox_mm
  const thin = r.thin_wall.fraction
  const over = r.overhang_fraction
  const items: [Level, string, string][] = [
    [r.watertight ? 'ok' : 'bad', 'Watertight', r.watertight ? `repair: ${r.repair ?? 'none'}` : 'holes left after repair'],
    [r.n_bodies === 1 ? 'ok' : 'warn', 'One body', `${r.n_bodies} bod${r.n_bodies === 1 ? 'y' : 'ies'}`],
    [
      x <= PLATE_MM && y <= PLATE_MM && z <= PLATE_MM ? 'ok' : 'bad',
      'Fits the build plate',
      `${x.toFixed(1)} × ${y.toFixed(1)} × ${z.toFixed(1)} mm on ${PLATE_MM} mm`,
    ],
    [
      thin === 0 ? 'ok' : thin < 0.02 ? 'warn' : 'bad',
      'Wall thickness',
      thin === 0
        ? `no walls under ${r.thin_wall.threshold_mm} mm`
        : `${thin < 0.001 ? '< 0.1' : (thin * 100).toFixed(1)}% under ${r.thin_wall.threshold_mm} mm (red on the model)`,
    ],
    [
      over < 0.1 ? 'ok' : over < 0.3 ? 'warn' : 'bad',
      'Overhangs',
      `${(over * 100).toFixed(0)}% of the surface over 45°${over >= 0.1 ? ': needs supports' : ''}`,
    ],
  ]
  for (const f of r.flags.filter((f) => f !== 'thin_walls' && f !== 'not_watertight_after_repair'))
    items.push(['warn', 'Note', f.replaceAll('_', ' ')])
  return items
}
