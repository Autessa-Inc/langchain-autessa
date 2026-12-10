// Local pack step, used until the @autessa packages are on npm.
//
// package.json declares real version ranges (for example "@autessa/core": "^0.1.0"), so a packed or
// published copy of this package resolves anywhere. This script builds and packs those packages from a
// sibling autessa-js checkout into vendor/, then points package-lock.json at the tarballs. `npm ci` and
// `npm install` then install from vendor/ without touching the ranges in package.json. vendor/SOURCE records
// the autessa-js commit and a digest of each tarball's contents.
//
//   npm run vendor                      # uses ../../autessa-js
//   npm run vendor -- <path-to-autessa-js>
//   npm run vendor -- --no-pack         # only re-point the lockfile at the tarballs already in vendor/
//   npm run vendor -- --check           # fail if vendor/ differs from what autessa-js would pack now
//   npm run vendor -- --check --no-build   # the same, without rebuilding autessa-js first
//
// --check compares the files inside each tarball (path and sha256), not the tarball bytes, so a repack of
// identical contents is not drift.
import { execFileSync, execSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { gunzipSync } from 'node:zlib';

// --- per repository -------------------------------------------------------------------------------
/** autessa-js package folder -> npm name. */
const PACKAGES = { core: '@autessa/core', cards: '@autessa/cards', firewall: '@autessa/firewall', rag: '@autessa/rag', agents: '@autessa/agents', synth: '@autessa/synth', evals: '@autessa/evals' };
/** package.json files (relative to the repo root) that depend on them. */
const MANIFESTS = ['package.json'];
/** Where autessa-js is, relative to the repo root, when no path is given. */
const DEFAULT_SOURCE = '../../autessa-js';
// ---------------------------------------------------------------------------------------------------

const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm';
const shell = process.platform === 'win32';

/** The files inside an npm tarball: path (without the leading `package/`) -> sha256. */
export function tarballFiles(tgzPath) {
  const buf = gunzipSync(readFileSync(tgzPath));
  const files = new Map();
  let offset = 0;
  let paxPath;
  while (offset + 512 <= buf.length) {
    const header = buf.subarray(offset, offset + 512);
    if (header.every((b) => b === 0)) break;
    const str = (start, len) => header.subarray(start, start + len).toString('utf8').replace(/\0.*$/s, '');
    const size = parseInt(str(124, 12).trim() || '0', 8);
    const type = String.fromCharCode(header[156] || 48);
    const prefix = str(345, 155);
    let name = prefix ? `${prefix}/${str(0, 100)}` : str(0, 100);
    const body = buf.subarray(offset + 512, offset + 512 + size);
    offset += 512 + Math.ceil(size / 512) * 512;
    if (type === 'x') {
      const m = body.toString('utf8').match(/\d+ path=([^\n]*)\n/);
      paxPath = m ? m[1] : undefined;
      continue;
    }
    if (type === 'g') continue;
    if (paxPath) {
      name = paxPath;
      paxPath = undefined;
    }
    if (type !== '0' && type !== '\0') continue;
    files.set(name.replace(/^[^/]+\//, ''), createHash('sha256').update(body).digest('hex'));
  }
  return files;
}

/** The files `npm pack` would put in the tarball for a package folder: path -> sha256. Does not build. */
export function packFiles(pkgDir) {
  const out = execSync('npm pack --dry-run --json --ignore-scripts', { cwd: pkgDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  const info = JSON.parse(out.slice(out.indexOf('[')))[0];
  const files = new Map();
  for (const f of info.files) files.set(f.path.replaceAll('\\', '/'), createHash('sha256').update(readFileSync(join(pkgDir, f.path))).digest('hex'));
  return files;
}

/** One digest for a file map: stable across repacks of the same contents. */
export function contentDigest(files) {
  const h = createHash('sha256');
  for (const p of [...files.keys()].sort()) h.update(`${p}\0${files.get(p)}\n`);
  return h.digest('hex');
}

/** What differs between two file maps, as `+ path` (only in `now`), `- path` (only in `vendored`) and `~ path`. */
export function diffFiles(vendored, now) {
  const out = [];
  for (const [p, h] of now) if (!vendored.has(p)) out.push(`+ ${p}`);
  else if (vendored.get(p) !== h) out.push(`~ ${p}`);
  for (const p of vendored.keys()) if (!now.has(p)) out.push(`- ${p}`);
  return out.sort((a, b) => a.slice(2).localeCompare(b.slice(2)));
}

/** Parses vendor/SOURCE: `autessa-js <commit>` then `<tarball> <digest>` per line. */
export function readSource(file) {
  const result = { commit: undefined, digests: new Map() };
  if (!existsSync(file)) return result;
  for (const line of readFileSync(file, 'utf8').split(/\r?\n/)) {
    const [a, b] = line.trim().split(/\s+/);
    if (!a || a.startsWith('#')) continue;
    if (a === 'autessa-js') result.commit = b;
    else if (b) result.digests.set(a, b);
  }
  return result;
}

/** The newest tarball in `vendor` for each package name. */
export function findTarballs(vendor, names) {
  const tarballs = {};
  for (const name of names) {
    const prefix = name.replace('@', '').replace('/', '-') + '-';
    const found = existsSync(vendor) ? readdirSync(vendor).filter((f) => f.startsWith(prefix) && /^\d/.test(f.slice(prefix.length)) && f.endsWith('.tgz')).sort() : [];
    if (found.length) tarballs[name] = join(vendor, found[found.length - 1]);
  }
  return tarballs;
}

function gitCommit(dir) {
  try {
    const sha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: dir, encoding: 'utf8' }).trim();
    const dirty = execFileSync('git', ['status', '--porcelain', '--', 'packages'], { cwd: dir, encoding: 'utf8' }).trim();
    return dirty ? `${sha}-dirty` : sha;
  } catch {
    return 'unknown';
  }
}

function main() {
  const here = dirname(fileURLToPath(import.meta.url));
  const repo = resolve(here, '..');
  const args = process.argv.slice(2);
  const noPack = args.includes('--no-pack');
  const check = args.includes('--check');
  const noBuild = args.includes('--no-build');
  const source = resolve(repo, args.find((a) => !a.startsWith('--')) ?? DEFAULT_SOURCE);
  const vendor = join(repo, 'vendor');
  const sourceFile = join(vendor, 'SOURCE');
  const run = (cmd, argv, cwd) => execFileSync(cmd, argv, { cwd, stdio: 'inherit', shell });
  const requireSource = () => {
    if (!existsSync(join(source, 'packages', 'core'))) {
      console.error(`autessa-js not found at ${source}. Pass its path: npm run vendor -- [--check] <path>`);
      process.exit(1);
    }
  };

  if (check) {
    requireSource();
    const recorded = readSource(sourceFile);
    const tarballs = findTarballs(vendor, Object.values(PACKAGES));
    const problems = [];
    for (const [dir, name] of Object.entries(PACKAGES)) {
      const tgz = tarballs[name];
      if (!tgz) {
        problems.push(`${name}: no tarball in vendor/`);
        continue;
      }
      const vendored = tarballFiles(tgz);
      const base = tgz.slice(vendor.length + 1);
      if (recorded.digests.get(base) !== contentDigest(vendored)) problems.push(`${name}: ${base} does not match vendor/SOURCE`);
      const pkgDir = join(source, 'packages', dir);
      if (!noBuild) execSync('npm run build', { cwd: pkgDir, stdio: ['ignore', 'ignore', 'inherit'] });
      const diff = diffFiles(vendored, packFiles(pkgDir));
      if (diff.length) problems.push(`${name}: vendored copy differs from autessa-js:\n    ${diff.join('\n    ')}`);
    }
    if (problems.length) {
      console.error(`vendor/ is out of date (recorded autessa-js ${recorded.commit ?? 'unknown'}, now ${gitCommit(source)}):\n  ${problems.join('\n  ')}\nRun: npm run vendor`);
      process.exit(1);
    }
    console.log(`vendor/ matches autessa-js (${gitCommit(source)}): ${Object.values(PACKAGES).join(', ')}`);
    return;
  }

  mkdirSync(vendor, { recursive: true });
  if (!noPack) {
    requireSource();
    for (const [dir, name] of Object.entries(PACKAGES)) {
      const prefix = name.replace('@', '').replace('/', '-') + '-';
      for (const f of readdirSync(vendor)) if (f.startsWith(prefix) && f.endsWith('.tgz')) rmSync(join(vendor, f));
      const pkgDir = join(source, 'packages', dir);
      run(npm, ['run', 'build'], pkgDir);
      run(npm, ['pack', '--pack-destination', vendor], pkgDir);
    }
  }

  const tarballs = findTarballs(vendor, Object.values(PACKAGES));
  for (const name of Object.values(PACKAGES)) {
    if (!tarballs[name]) {
      console.error(`No ${name.replace('@', '').replace('/', '-')}-*.tgz in vendor/. Run without --no-pack first.`);
      process.exit(1);
    }
  }
  if (!noPack) {
    const lines = [`autessa-js ${gitCommit(source)}`];
    for (const tgz of Object.values(tarballs)) lines.push(`${tgz.slice(vendor.length + 1)} ${contentDigest(tarballFiles(tgz))}`);
    writeFileSync(sourceFile, lines.join('\n') + '\n');
  }

  // Point the manifests at the tarballs, install (which pins the lockfile to them), then put the ranges back
  // and install again: the lockfile keeps the file: resolution, package.json keeps the ranges.
  const originals = new Map();
  for (const m of MANIFESTS) {
    const file = join(repo, m);
    const text = readFileSync(file, 'utf8');
    originals.set(file, text);
    const pkg = JSON.parse(text);
    for (const field of ['dependencies', 'devDependencies', 'optionalDependencies']) {
      for (const name of Object.keys(pkg[field] ?? {})) {
        if (tarballs[name]) pkg[field][name] = 'file:' + relative(dirname(file), tarballs[name]).replaceAll('\\', '/');
      }
    }
    writeFileSync(file, JSON.stringify(pkg, null, 2) + '\n');
  }
  const lock = join(repo, 'package-lock.json');
  try {
    // Drop the old pins so the new tarballs' integrity is recorded.
    if (existsSync(lock)) {
      const l = JSON.parse(readFileSync(lock, 'utf8'));
      for (const key of Object.keys(l.packages ?? {})) {
        if (Object.keys(tarballs).some((n) => key === `node_modules/${n}` || key.endsWith(`/node_modules/${n}`))) delete l.packages[key];
      }
      writeFileSync(lock, JSON.stringify(l, null, 2) + '\n');
    }
    run(npm, ['install', '--no-audit', '--no-fund'], repo);
  } finally {
    for (const [file, text] of originals) writeFileSync(file, text);
  }
  run(npm, ['install', '--no-audit', '--no-fund'], repo);
  console.log('Vendored:', Object.values(PACKAGES).join(', '));
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) main();
