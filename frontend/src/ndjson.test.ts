import { describe, expect, it } from 'vitest'
import { parseNdjson } from './ndjson'

function streamOf(...chunks: (string | Uint8Array)[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder()
  return new ReadableStream({
    start(c) {
      for (const x of chunks) c.enqueue(typeof x === 'string' ? enc.encode(x) : x)
      c.close()
    },
  })
}

async function all(s: ReadableStream<Uint8Array>) {
  const out: unknown[] = []
  for await (const v of parseNdjson(s)) out.push(v)
  return out
}

describe('parseNdjson', () => {
  it('yields one value per line, in order', async () => {
    const s = streamOf('{"type":"progress","pct":0.1}\n{"type":"progress","pct":0.5}\n{"type":"result"}\n')
    expect(await all(s)).toEqual([
      { type: 'progress', pct: 0.1 },
      { type: 'progress', pct: 0.5 },
      { type: 'result' },
    ])
  })

  it('joins lines split across chunks and keeps a last line without newline', async () => {
    expect(await all(streamOf('{"a":', '1}\n{"b"', ':2}\n\n{"c":3}'))).toEqual([{ a: 1 }, { b: 2 }, { c: 3 }])
  })

  it('decodes a multi-byte character split between chunks', async () => {
    const bytes = new TextEncoder().encode('{"msg":"20 mm ± 1"}\n')
    const cut = bytes.indexOf(0xc2) + 1 // inside the two-byte ±
    expect(await all(streamOf(bytes.slice(0, cut), bytes.slice(cut)))).toEqual([{ msg: '20 mm ± 1' }])
  })

  it('throws on a malformed line', async () => {
    await expect(all(streamOf('{"ok":1}\nnot json\n'))).rejects.toThrow(SyntaxError)
  })
})
