export type Segment = { kind: 'text' | 'code'; text: string };

/**
 * Split an answer into prose and fenced code blocks. Tolerates a half-streamed answer:
 * an unclosed ``` fence is treated as code running to the end, so code never flashes as prose.
 */
export function splitCodeBlocks(markdown: string): Segment[] {
  const segments: Segment[] = [];
  const parts = markdown.split('```');
  parts.forEach((part, i) => {
    if (i % 2 === 0) {
      const text = part.trim();
      if (text) segments.push({ kind: 'text', text });
    } else {
      // Drop the language tag on the fence's first line (```python).
      const code = part.replace(/^[^\n]*\n/, '').replace(/\n+$/, '');
      if (code) segments.push({ kind: 'code', text: code });
    }
  });
  return segments;
}

/** Strip the [n] source markers local models emit; the citations list shows them instead. */
export const stripMarkers = (text: string) => text.replace(/\s?\[\d+\]/g, '');

/** "CORS > Use CORSMiddleware" -> "Use CORSMiddleware · CORS". */
export function shortTitle(breadcrumb: string): string {
  const parts = breadcrumb.split('>').map((s) => s.trim());
  return parts.length > 1 ? `${parts[parts.length - 1]} · ${parts[0]}` : breadcrumb;
}
