import assert from 'node:assert/strict';
import { test } from 'node:test';

import { shortTitle, splitCodeBlocks, stripMarkers } from './format.ts';

test('splits prose and fenced code, dropping the language tag', () => {
  const md = 'Use it:\n```python\napp.add_middleware(X)\n```\nDone.';
  assert.deepEqual(splitCodeBlocks(md), [
    { kind: 'text', text: 'Use it:' },
    { kind: 'code', text: 'app.add_middleware(X)' },
    { kind: 'text', text: 'Done.' },
  ]);
});

test('an unclosed fence mid-stream renders as code', () => {
  assert.deepEqual(splitCodeBlocks('Try:\n```py\nx = 1\ny ='), [
    { kind: 'text', text: 'Try:' },
    { kind: 'code', text: 'x = 1\ny =' },
  ]);
});

test('strips [n] markers without leaving double spaces', () => {
  assert.equal(stripMarkers('Use the middleware [1]. And more [2][3].'), 'Use the middleware. And more.');
});

test('shortTitle puts the section first', () => {
  assert.equal(shortTitle('CORS > Use CORSMiddleware'), 'Use CORSMiddleware · CORS');
  assert.equal(shortTitle('Tutorial'), 'Tutorial');
});
