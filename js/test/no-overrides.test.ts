import { readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import type { InspectRequest } from '@autessa/firewall';

// The inspect API no longer takes `overrides` (autessa-js-internal#6), so the vendored packages must not
// offer it either.

const vendor = resolve(__dirname, '..', 'vendor');

/** The text files inside an npm tarball: path (without the leading `package/`) -> contents. */
function tarballText(tgz: string): Map<string, string> {
  const buf = gunzipSync(readFileSync(tgz));
  const out = new Map<string, string>();
  let offset = 0;
  let longName: string | undefined;
  while (offset + 512 <= buf.length) {
    const header = buf.subarray(offset, offset + 512);
    if (header.every((b) => b === 0)) break;
    const str = (start: number, len: number) => header.subarray(start, start + len).toString('utf8').replace(/\0.*$/s, '');
    const size = parseInt(str(124, 12).trim() || '0', 8);
    const type = String.fromCharCode(header[156] || 48);
    const prefix = str(345, 155);
    const body = buf.subarray(offset + 512, offset + 512 + size);
    offset += 512 + Math.ceil(size / 512) * 512;
    if (type === 'x') {
      longName = body.toString('utf8').match(/\d+ path=([^\n]*)\n/)?.[1];
      continue;
    }
    const name = longName ?? (prefix ? `${prefix}/${str(0, 100)}` : str(0, 100));
    longName = undefined;
    if (type === '0' || type === '\0') out.set(name.replace(/^[^/]+\//, ''), body.toString('utf8'));
  }
  return out;
}

describe('vendored packages: no inspect overrides', () => {
  // The packages that carry the inspect API: @autessa/core (the generated API types) and @autessa/firewall.
  const tarballs = readdirSync(vendor).filter((f) => /^autessa-(core|firewall)-.*\.tgz$/.test(f));

  it('finds both tarballs', () => expect(tarballs).toHaveLength(2));

  it.each(tarballs)('%s offers no `overrides`', (tgz) => {
    for (const [path, text] of tarballText(join(vendor, tgz))) {
      if (!/\.(d\.c?ts|js|cjs|mjs|md)$/.test(path)) continue;
      expect(/\boverrides\b/.test(text), `${tgz}: ${path} mentions overrides`).toBe(false);
    }
  });

  it('InspectRequest has no `overrides` field', () => {
    const req: InspectRequest = {
      sessionId: 'conv-1',
      phase: 'USER_INPUT',
      text: 'hi',
      // @ts-expect-error `overrides` was removed from the inspect API.
      overrides: { mode: 'MONITOR' },
    };
    expect(req.sessionId).toBe('conv-1');
  });
});
