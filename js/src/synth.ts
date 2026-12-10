import { BaseDocumentLoader } from '@langchain/core/document_loaders/base';
import { Document } from '@langchain/core/documents';
import type { AutessaClient, AutessaClientOptions, AutessaDbColumnDefinition } from '@autessa/core';
import { Synth, toEvalCases, toSeed, type EvalMapping, type Row } from '@autessa/synth';
import { toTurns, type GradeCase } from './evals';

export interface AutessaSynthLoaderOptions {
  /** A synthetic-data job: its staged batches, or its exported file with `export: true`. */
  jobId?: string;
  /** Read the job's exported dataset file instead of its staged batches. */
  export?: boolean;
  /** The file format to ask the export for (`json`, `csv`, ...). */
  exportFormat?: string;
  /** Wait for the job to finish (or reach review) first. */
  wait?: boolean;
  /** For a few rows generated right away (no job). */
  description?: string;
  columns?: AutessaDbColumnDefinition[];
  rowCount?: number;
  examples?: Row[];
  /** Which columns make up `pageContent`. Default: every column. */
  contentColumns?: string[];
  client?: AutessaClient | AutessaClientOptions;
  /** Use an existing Synth instance. */
  synth?: Synth;
  /** The fetch used to download an export (default: the global fetch). */
  fetch?: typeof fetch;
}

/** Rows from an exported dataset file: JSON (a list, or `{ rows }`), JSON Lines, or CSV. */
export function rowsFromFile(text: string): Row[] {
  const t = text.replace(/^﻿/, '').trim();
  if (!t) return [];
  if (t.startsWith('[') || t.startsWith('{')) {
    try {
      const parsed = JSON.parse(t) as unknown;
      if (Array.isArray(parsed)) return parsed as Row[];
      const rows = (parsed as { rows?: unknown }).rows;
      return Array.isArray(rows) ? (rows as Row[]) : [parsed as Row];
    } catch {
      return t.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l) as Row);
    }
  }
  return parseCsv(t);
}

function parseCsv(text: string): Row[] {
  const records: string[][] = [];
  let field = '';
  let record: string[] = [];
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') {
      record.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      record.push(field);
      records.push(record);
      record = [];
      field = '';
    } else field += ch;
  }
  record.push(field);
  records.push(record);
  const [header, ...rest] = records;
  if (!header) return [];
  return rest
    .filter((r) => r.some((c) => c !== ''))
    .map((r) => Object.fromEntries(header.map((h, i) => [h, r[i] ?? ''])));
}

const cell = (v: unknown): string => (typeof v === 'string' ? v : JSON.stringify(v ?? ''));

/**
 * Loads synthetic rows from Autessa as Documents.
 *
 *   const docs = await new AutessaSynthLoader({ description: 'Support tickets for a phone company', rowCount: 5 }).load();
 *   const fromJob = await new AutessaSynthLoader({ jobId: 'job_123', contentColumns: ['question'] }).load();
 *
 * Each Document's `pageContent` is the `contentColumns` (one column: its value; several, or all by
 * default: `column: value` lines), and its `metadata` is the whole row as plain values.
 */
export class AutessaSynthLoader extends BaseDocumentLoader {
  private readonly synth: Synth;
  private readonly opts: AutessaSynthLoaderOptions;

  constructor(options: AutessaSynthLoaderOptions) {
    super();
    if (!options.jobId && !options.description && !options.columns) {
      throw new Error('AutessaSynthLoader needs a jobId, or a description and/or columns to generate rows.');
    }
    if (options.jobId && (options.description || options.columns)) {
      throw new Error('Pass a jobId or a description to generate from, not both.');
    }
    this.opts = options;
    this.synth = options.synth ?? new Synth(options.client);
  }

  /** The rows as plain `{ column: value }` objects. */
  async loadRows(): Promise<Row[]> {
    const o = this.opts;
    if (!o.jobId) {
      // Autessa generates from columns: with only a description, propose them first, as the Autessa app does.
      let columns = o.columns;
      if (!columns?.length && o.description) {
        const { schema } = await this.synth.proposeSchema({ description: o.description, ...(o.examples ? { examples: o.examples } : {}) });
        columns = schema.columnDefinitions;
        if (!columns?.length) throw new Error('No columns could be proposed for that description; pass columns.');
      }
      const { rows } = await this.synth.generate({
        ...(o.description !== undefined ? { description: o.description } : {}),
        ...(columns ? { columns } : {}),
        ...(o.rowCount !== undefined ? { rowCount: o.rowCount } : {}),
        ...(o.examples ? { examples: o.examples } : {}),
      });
      return toSeed(rows);
    }
    if (o.wait) await this.synth.waitForJob(o.jobId);
    if (o.export) {
      const { downloadUrl } = await this.synth.export(o.jobId, o.exportFormat ? { format: o.exportFormat } : {});
      const fetchFn = o.fetch ?? globalThis.fetch;
      const res = await fetchFn(downloadUrl);
      if (!res.ok) throw new Error(`Could not download the export of job ${o.jobId} (${res.status}). Export links expire; try again.`);
      return toSeed(rowsFromFile(await res.text()));
    }
    const rows: Row[] = [];
    const seen = new Set<number>();
    let batchIndex: number | undefined;
    for (;;) {
      const page = await this.synth.preview(o.jobId, batchIndex !== undefined ? { batchIndex } : {});
      rows.push(...page.rows);
      const next = page.nextBatchIndex;
      if (next === undefined || next === null || seen.has(next) || next === page.batchIndex) break;
      seen.add(next);
      batchIndex = next;
    }
    return toSeed(rows);
  }

  private toDocument(row: Row): Document {
    const cols = this.opts.contentColumns ?? Object.keys(row);
    const pageContent = cols.length === 1 ? cell(row[cols[0]!]) : cols.map((c) => `${c}: ${cell(row[c])}`).join('\n');
    return new Document({ pageContent, metadata: { ...row } });
  }

  async load(): Promise<Document[]> {
    return (await this.loadRows()).map((r) => this.toDocument(r));
  }

  /**
   * The rows as grading cases (`toEvalCases`), with roles as `evals.grade` takes them (`USER`, `ASSISTANT`).
   * Pass each to `AutessaGrader.gradeCase` or `evals.grade`.
   */
  async loadEvalCases(mapping: EvalMapping): Promise<GradeCase[]> {
    return toEvalCases(await this.loadRows(), mapping).map((c) => ({ ...c, turns: toTurns(c.turns) }));
  }
}
