import assert from 'node:assert/strict';
import { test } from 'node:test';

import { SseParser } from './sse.ts';

test('parses whole events', () => {
  const p = new SseParser();
  const out = p.push('event: delta\ndata: {"text":"Hi"}\n\nevent: done\ndata: {"ok":true}\n\n');
  assert.deepEqual(out, [
    { event: 'delta', data: { text: 'Hi' } },
    { event: 'done', data: { ok: true } },
  ]);
});

test('buffers an event split across chunks, even mid-line', () => {
  const p = new SseParser();
  assert.deepEqual(p.push('event: del'), []);
  assert.deepEqual(p.push('ta\ndata: {"text":"a'), []);
  assert.deepEqual(p.push('b"}\n'), []);
  assert.deepEqual(p.push('\n'), [{ event: 'delta', data: { text: 'ab' } }]);
});

test('handles CRLF, comments and non-JSON data', () => {
  const p = new SseParser();
  const out = p.push(': ping\r\n\r\nevent: note\r\ndata: plain text\r\n\r\n');
  assert.deepEqual(out, [{ event: 'note', data: 'plain text' }]);
});
