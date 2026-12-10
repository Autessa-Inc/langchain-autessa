// Retrieve passages from a Drive and print them.
// Run: AUTESSA_API_KEY=... AUTESSA_DRIVE_ID=... npx tsx examples/retriever.ts
import { AutessaRetriever } from '@autessa/langchain';

const retriever = new AutessaRetriever({ drive: process.env.AUTESSA_DRIVE_ID!, topK: 3 });
for (const doc of await retriever.invoke('refund policy')) {
  console.log(`${doc.metadata.source} (score ${doc.metadata.score}): ${doc.pageContent}`);
}
