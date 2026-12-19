import { fetch } from 'expo/fetch';

import { SseParser } from './sse.ts';

export type Citation = { url: string; title: string; cited_text: string };
export type Source = { url: string; title: string; score: number };

export type FinalAnswer = {
  question: string;
  text: string;
  citations: Citation[];
  sources: Source[];
  refused: boolean;
  backend: string;
  model: string;
  latency_s: number;
};

export type StreamHandlers = {
  onSources?: (sources: Source[]) => void;
  onDelta: (text: string) => void;
  onDone: (answer: FinalAnswer) => void;
};

export class ApiError extends Error {}

const clean = (baseUrl: string) => baseUrl.trim().replace(/\/+$/, '');

/** Stream an answer from POST /ask/stream. Resolves when the stream ends; throws ApiError on failure. */
export async function streamAnswer(
  baseUrl: string,
  question: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let res;
  try {
    res = await fetch(`${clean(baseUrl)}/ask/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch {
    throw new ApiError(`Can't reach the server at ${clean(baseUrl)}. Is it running on the same network?`);
  }
  if (!res.ok) {
    const detail = await res.text().catch(() => '');
    throw new ApiError(detail ? `Server said ${res.status}: ${detail}` : `Server said ${res.status}`);
  }
  if (!res.body) throw new ApiError('The server returned no stream.');

  const parser = new SseParser();
  const decoder = new TextDecoder();
  const reader = res.body.getReader();
  let finished = false;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const { event, data } of parser.push(decoder.decode(value, { stream: true }))) {
      if (event === 'sources') handlers.onSources?.(data as Source[]);
      else if (event === 'delta') handlers.onDelta((data as { text: string }).text);
      else if (event === 'done') {
        finished = true;
        handlers.onDone(data as FinalAnswer);
      } else if (event === 'error') throw new ApiError((data as { message: string }).message);
    }
  }
  if (!finished) throw new ApiError('The answer stream ended early.');
}

export async function sendFeedback(
  baseUrl: string,
  answer: FinalAnswer,
  rating: 'up' | 'down',
  comment = '',
): Promise<void> {
  const res = await fetch(`${clean(baseUrl)}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question: answer.question,
      rating,
      answer: answer.text,
      refused: answer.refused,
      cited_urls: answer.citations.map((c) => c.url),
      comment,
    }),
  });
  if (!res.ok) throw new ApiError(`Couldn't save feedback (${res.status}).`);
}
