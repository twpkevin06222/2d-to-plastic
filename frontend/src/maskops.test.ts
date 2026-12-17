import { describe, expect, it } from 'vitest'
import { growShrink, stroke, type Mask } from './maskops'

const blank = (w: number, h: number): Mask => ({ data: new Uint8Array(w * h), w, h })
const at = (m: Mask, x: number, y: number) => m.data[y * m.w + x]
const count = (m: Mask) => m.data.reduce((a, b) => a + b, 0)

/** A filled square [x0, x1) x [y0, y1). */
function square(w: number, h: number, x0: number, y0: number, x1: number, y1: number): Mask {
  const m = blank(w, h)
  for (let y = y0; y < y1; y++) m.data.fill(1, y * w + x0, y * w + x1)
  return m
}

describe('stroke', () => {
  it('paints a round dab', () => {
    const m = blank(21, 21)
    stroke(m, 10, 10, 10, 10, 5, 1)
    expect(at(m, 10, 10)).toBe(1)
    expect(at(m, 15, 10)).toBe(1) // on the radius
    expect(at(m, 14, 14)).toBe(0) // corner of the bounding square, outside the circle
    expect(count(m)).toBe(81) // lattice points within r = 5
  })

  it('paints a continuous line, even when the pointer jumps far', () => {
    const m = blank(100, 20)
    stroke(m, 5, 10, 95, 10, 2, 1)
    for (let x = 5; x <= 95; x++) expect(at(m, x, 10)).toBe(1)
  })

  it('erases, clips at the border and reports the touched rectangle', () => {
    const m = square(20, 20, 0, 0, 20, 20)
    const rect = stroke(m, 0, 0, 0, 0, 3, 0)
    expect(at(m, 0, 0)).toBe(0)
    expect(at(m, 4, 0)).toBe(1)
    expect(rect).toEqual([0, 0, 4, 4])
  })
})

describe('growShrink', () => {
  it('grows round, not square', () => {
    const m = blank(41, 41)
    m.data[20 * 41 + 20] = 1
    const g = growShrink(m, 10)
    expect(at(g, 30, 20)).toBe(1)
    expect(at(g, 28, 28)).toBe(0) // distance 11.3: outside a round grow, inside a square one
    expect(count(g)).toBe(317) // lattice points within r = 10
  })

  it('shrinks by the given width and can undo a grow on a plain shape', () => {
    const m = square(60, 60, 20, 20, 40, 40)
    const s = growShrink(m, -3)
    expect(count(s)).toBe(14 * 14)
    expect(at(s, 23, 23)).toBe(1)
    expect(at(s, 22, 30)).toBe(0)
    expect(growShrink(growShrink(m, 5), -5).data).toEqual(m.data)
  })

  it('does not shrink away from the photo border, and closes small gaps when grown', () => {
    const edge = square(20, 20, 0, 0, 10, 20) // touches the left, top and bottom border
    expect(at(growShrink(edge, -2), 0, 0)).toBe(1)
    const gap = square(30, 10, 0, 0, 30, 10)
    gap.data.fill(0, 5 * 30 + 14, 5 * 30 + 16) // a 2 px hole
    expect(count(growShrink(gap, 1))).toBe(300)
  })

  it('leaves an empty mask empty and a full one full', () => {
    expect(count(growShrink(blank(10, 10), 3))).toBe(0)
    expect(count(growShrink(square(10, 10, 0, 0, 10, 10), -3))).toBe(100)
  })
})
