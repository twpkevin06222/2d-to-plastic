import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { NumberField } from './ui'

describe('NumberField hint', () => {
  it('shows the hint and links it to the input', () => {
    const html = renderToStaticMarkup(<NumberField id="f" label="Nozzle" value={0.4} hint="Thin walls" onChange={() => {}} />)
    expect(html).toContain('aria-describedby="f-hint"')
    expect(html).toContain('<small id="f-hint" class="note">Thin walls</small>')
  })

  it('renders no hint or link without one', () => {
    const html = renderToStaticMarkup(<NumberField id="f" label="Nozzle" value={0.4} onChange={() => {}} />)
    expect(html).not.toContain('aria-describedby')
    expect(html).not.toContain('<small')
  })
})
