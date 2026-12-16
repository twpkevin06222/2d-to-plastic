import { describe, expect, it } from 'vitest'
import { assignFilaments, filamentSlots } from './filaments'

describe('filamentSlots', () => {
  it('gives parts of the same colour one slot, case-insensitively, numbered in part order', () => {
    const r = filamentSlots({ 2: '#ff0000', 0: '#000000', 1: '#FF0000', 3: '#00ae42' })
    expect(r.slotColors).toEqual(['#000000', '#FF0000', '#00AE42'])
    expect(r.partSlot).toEqual({ 0: 1, 1: 2, 2: 2, 3: 3 })
    expect(r.slotParts).toEqual([[0], [1, 2], [3]])
  })

  it('dedups two palette entries with the same hex into one filament', () => {
    const palette = ['#F4EE2A', '#000000', '#f4ee2a']
    const r = filamentSlots({ 0: palette[0], 1: palette[2], 2: palette[1] })
    expect(r.slotColors).toHaveLength(2)
    expect(r.partSlot[0]).toBe(r.partSlot[1])
  })
})

describe('assignFilaments', () => {
  it('keeps existing choices and gives new parts unused filaments first', () => {
    expect(assignFilaments(['#a', '#b', '#c'], { '#b': 0 }, 4)).toEqual({ '#a': 1, '#b': 0, '#c': 2 })
  })

  it('cycles when there are more parts than filaments, and drops out-of-palette choices', () => {
    expect(assignFilaments(['#a', '#b', '#c'], { '#a': 5 }, 2)).toEqual({ '#a': 0, '#b': 1, '#c': 0 })
  })
})
