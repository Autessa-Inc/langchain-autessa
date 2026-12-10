import { execSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { contentDigest, diffFiles, findTarballs, packFiles, readSource, tarballFiles } from '../scripts/vendor-autessa.mjs';

const vendor = resolve(__dirname, '..', 'vendor');

describe('vendor --check', () => {
  const dir = mkdtempSync(join(tmpdir(), 'vendor-check-'));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it('every vendored tarball matches the digest recorded in vendor/SOURCE', () => {
    const recorded = readSource(join(vendor, 'SOURCE'));
    expect(recorded.commit).toMatch(/^[0-9a-f]{40}/);
    const tarballs = readdirSync(vendor).filter((f) => f.endsWith('.tgz'));
    expect(tarballs.length).toBeGreaterThan(0);
    for (const t of tarballs) expect(recorded.digests.get(t), t).toBe(contentDigest(tarballFiles(join(vendor, t))));
  });

  it('compares package contents, and reports a changed or added file as drift', () => {
    const pkg = join(dir, 'pkg');
    mkdirSync(pkg);
    writeFileSync(join(pkg, 'package.json'), JSON.stringify({ name: '@autessa/fake', version: '0.1.0', files: ['index.js', 'extra.js'] }));
    writeFileSync(join(pkg, 'index.js'), 'export const a = 1;\n');
    execSync(`npm pack --pack-destination "${dir}" --ignore-scripts`, { cwd: pkg, stdio: 'ignore' });
    const tgz = findTarballs(dir, ['@autessa/fake'])['@autessa/fake']!;
    const vendored = tarballFiles(tgz);
    expect([...vendored.keys()].sort()).toEqual(['index.js', 'package.json']);
    expect(diffFiles(vendored, packFiles(pkg))).toEqual([]);

    writeFileSync(join(pkg, 'index.js'), 'export const a = 2;\n');
    writeFileSync(join(pkg, 'extra.js'), 'export {};\n');
    expect(diffFiles(vendored, packFiles(pkg))).toEqual(['+ extra.js', '~ index.js']);
    expect(contentDigest(packFiles(pkg))).not.toBe(contentDigest(vendored));
  }, 60_000);
});
