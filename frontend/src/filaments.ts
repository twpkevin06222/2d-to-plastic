/** Filament palette and part -> filament slot numbering. */

export const MAX_FILAMENTS = 16
export const AMS_SLOTS = 4

/** Common Bambu PLA Basic colours (approximate hex), in the order they are offered. */
export const BAMBU_PLA_BASIC = [
  '#FFFFFF', // Jade White
  '#000000', // Black
  '#C12E1F', // Red
  '#F4EE2A', // Yellow
  '#0A2989', // Blue
  '#00AE42', // Bambu Green
  '#FF6A13', // Orange
  '#8E9089', // Gray
  '#A6A9AA', // Silver
  '#5E43B7', // Purple
  '#0086D6', // Cyan
  '#F55A74', // Pink
  '#9D432C', // Brown
  '#F7E6DE', // Beige
  '#E4BD68', // Gold
  '#EC008C', // Magenta
]

export const HEX = /^#[0-9A-Fa-f]{6}$/

export interface Slots {
  /** part id -> 1-based filament slot */
  partSlot: Record<number, number>
  /** slot n is slotColors[n - 1] (upper-case hex) */
  slotColors: string[]
  /** slot n holds slotParts[n - 1] */
  slotParts: number[][]
}

/** One slot per distinct colour (case-insensitive), numbered in part order, so parts with the
 * same colour share a filament. Mirrors the server's default (export_3mf.filament_slots). */
export function filamentSlots(partColors: Record<number, string>): Slots {
  const slotColors: string[] = []
  const slotParts: number[][] = []
  const partSlot: Record<number, number> = {}
  const ids = Object.keys(partColors).map(Number).sort((a, b) => a - b)
  for (const id of ids) {
    const hex = partColors[id].toUpperCase()
    let i = slotColors.indexOf(hex)
    if (i < 0) {
      i = slotColors.push(hex) - 1
      slotParts.push([])
    }
    slotParts[i].push(id)
    partSlot[id] = i + 1
  }
  return { partSlot, slotColors, slotParts }
}

/** Give every part key without a filament one: the first filament no other part uses, else
 * cycle through the palette. Keys are the parts' server colours, which survive merges and
 * clicks while part ids are renumbered. */
export function assignFilaments(
  keys: string[],
  current: Record<string, number>,
  paletteSize: number,
): Record<string, number> {
  const out: Record<string, number> = {}
  for (const k of keys) if (current[k] !== undefined && current[k] < paletteSize) out[k] = current[k]
  keys.forEach((k, i) => {
    if (out[k] !== undefined) return
    const used = new Set(Object.values(out))
    let f = 0
    while (f < paletteSize && used.has(f)) f++
    out[k] = f < paletteSize ? f : i % paletteSize
  })
  return out
}
