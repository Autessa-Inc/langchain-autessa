import { BaseRetriever, type BaseRetrieverInput } from '@langchain/core/retrievers';
import { Document } from '@langchain/core/documents';
import type { AutessaClient, AutessaClientOptions } from '@autessa/core';
import { Rag, type DriveSearch, type Hit } from '@autessa/rag';

/** Search a table's vectorized column... */
export interface TableSource {
  table: string;
  column: string;
  scoreThreshold?: number;
}

/** ...or the files in a Drive. */
export interface DriveSource {
  drive: string;
  filters?: DriveSearch['filters'];
}

export type AutessaRetrieverInput = BaseRetrieverInput &
  (TableSource | DriveSource) & {
    /** Results to return. Default 5. */
    topK?: number;
    client?: AutessaClient | AutessaClientOptions;
    /** Use an existing Rag instance. */
    rag?: Rag;
  };

/**
 * Turns an Autessa search hit into a LangChain Document. For a Drive hit `metadata.source` is the file path
 * (`metadata.path`), never replaced by anything else in the hit; otherwise it is the hit's `source`. The hit's
 * `source` is always in `metadata.autessaSource`.
 */
export function hitToDocument(hit: Hit): Document {
  const meta = (hit.metadata ?? {}) as Record<string, unknown>;
  const path = meta['path'];
  const source = typeof path === 'string' && path ? path : hit.source;
  return new Document({
    pageContent: hit.text,
    id: hit.id,
    metadata: { ...meta, id: hit.id, score: hit.score, source, autessaSource: hit.source },
  });
}

/**
 * Retrieves from an AutessaDB table or a Drive.
 *
 *   const retriever = new AutessaRetriever({ drive: 'drv_123', topK: 5 });
 *   const docs = await retriever.invoke('refund policy');
 */
export class AutessaRetriever extends BaseRetriever {
  static override lc_name(): string {
    return 'AutessaRetriever';
  }

  lc_namespace = ['autessa', 'retrievers'];

  private readonly rag: Rag;
  private readonly source: TableSource | DriveSource;
  private readonly topK: number;

  constructor(fields: AutessaRetrieverInput) {
    super(fields);
    this.rag = fields.rag ?? new Rag(fields.client);
    this.topK = fields.topK ?? 5;
    if ('table' in fields && fields.table) {
      this.source = {
        table: fields.table,
        column: fields.column,
        ...(fields.scoreThreshold !== undefined ? { scoreThreshold: fields.scoreThreshold } : {}),
      };
    } else if ('drive' in fields && fields.drive) {
      this.source = { drive: fields.drive, ...(fields.filters ? { filters: fields.filters } : {}) };
    } else {
      throw new Error('AutessaRetriever needs either { table, column } or { drive }.');
    }
  }

  override async _getRelevantDocuments(query: string): Promise<Document[]> {
    const { hits } = await this.rag.search({ ...this.source, query, topK: this.topK } as Parameters<Rag['search']>[0]);
    return hits.map(hitToDocument);
  }
}
