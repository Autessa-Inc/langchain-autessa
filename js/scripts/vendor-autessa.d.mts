/** Types for the helpers vendor-autessa.mjs exports (used by the tests). */
export function tarballFiles(tgzPath: string): Map<string, string>;
export function packFiles(pkgDir: string): Map<string, string>;
export function contentDigest(files: Map<string, string>): string;
export function diffFiles(vendored: Map<string, string>, now: Map<string, string>): string[];
export function readSource(file: string): { commit: string | undefined; digests: Map<string, string> };
export function findTarballs(vendor: string, names: string[]): Record<string, string>;
