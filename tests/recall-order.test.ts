/**
 * Regression: the auto-recall handler must hand the reranker a candidate
 * list sorted by score descending.
 *
 * Bug: recall.ts merges per-pool results (agent_memory+tools first, then
 * mistakes, shared knowledge, shared rules) and mutates scores afterwards
 * (source weighting, temporal decay, normalization) WITHOUT re-sorting.
 * The reranker's contract (documented in blendByRank/computeRerankerGate)
 * is "candidates sorted by vector score descending" — its dynamic gate
 * inspects the first 5 array positions as the top candidates, and RRF
 * fusion uses array position as the vector rank. An unsorted list makes
 * both decisions on the wrong documents.
 *
 * Trigger: agent_memory chunks score below a boosted mistake chunk, so
 * after weighting the highest-scoring chunk sits LAST in the array.
 */

import { describe, it, expect } from "vitest";

import { createAutoRecallHandler } from "../src/auto/recall.js";
import type { RerankOptions, Reranker } from "../src/rerank/reranker.js";
import type {
  BackendStatus,
  MemoryChunk,
  SearchOptions,
  SearchResult,
  StorageBackend,
} from "../src/storage/backend.js";
import type { AutoRecallConfig } from "../src/config.js";

function makeChunk(id: string, path: string, text: string): MemoryChunk {
  return {
    id,
    path,
    source: "memory",
    agent_id: "test-agent",
    start_line: 0,
    end_line: 1,
    text,
    vector: [],
    updated_at: new Date().toISOString(),
  };
}

function makeResult(id: string, path: string, text: string, score: number): SearchResult {
  return { chunk: makeChunk(id, path, text), score, snippet: text };
}

class FakeBackend implements StorageBackend {
  constructor(private byPool: Map<string, SearchResult[]>) {}
  async open(): Promise<void> {}
  async close(): Promise<void> {}
  async upsert(_chunks: MemoryChunk[]): Promise<void> {}
  async deleteByPath(_path: string, _agentId?: string): Promise<number> {
    return 0;
  }
  async deleteById(_ids: string[]): Promise<void> {}
  async vectorSearch(_queryVector: number[], opts: SearchOptions): Promise<SearchResult[]> {
    const pools = opts.pools ?? [];
    for (const p of pools) {
      const hits = this.byPool.get(p);
      if (hits) return hits;
    }
    return [];
  }
  async ftsSearch(_query: string, _opts: SearchOptions): Promise<SearchResult[]> {
    return [];
  }
  async listPaths(): Promise<Array<{ path: string; agentId: string; updatedAt: string; chunkCount: number }>> {
    return [];
  }
  async getById(_id: string): Promise<MemoryChunk | null> {
    return null;
  }
  async getByIds(_ids: string[]): Promise<MemoryChunk[]> {
    return [];
  }
  async readFile(params: { path: string }): Promise<{ text: string; path: string }> {
    return { text: "", path: params.path };
  }
  async status(): Promise<BackendStatus> {
    return { backend: "lancedb", chunkCount: 0, tableExists: false, ready: true };
  }
}

describe("recall → reranker candidate ordering contract", () => {
  it("passes candidates to the reranker sorted by score descending", async () => {
    // agent_memory chunks: middling scores. mistake chunk: low raw score but
    // boosted 1.6x by source/path weighting, ending up with the highest score.
    const agentPool = [
      makeResult("agent-a", "notes/alpha.md", "alpha topic overview covering widget calibration procedures", 0.5),
      makeResult("agent-b", "notes/beta.md", "beta topic overview covering gadget calibration routines", 0.4),
    ];
    const mistakePool = [
      makeResult(
        "mistake-m",
        "mistakes/2026-01-01-widget.md",
        "gamma root cause analysis of the widget calibration failure found stale firmware",
        0.3,
      ),
    ];
    const backend = new FakeBackend(
      new Map<string, SearchResult[]>([
        ["agent_memory", agentPool],
        ["agent_tools", []],
        ["agent_mistakes", mistakePool],
        ["shared_mistakes", []],
        ["shared_knowledge", []],
        ["shared_rules", []],
      ]),
    );

    let captured: SearchResult[] | null = null;
    const reranker: Reranker = {
      async rerank(
        _query: string,
        candidates: SearchResult[],
        _topN?: number,
        _options?: RerankOptions,
      ): Promise<SearchResult[]> {
        captured = [...candidates];
        return candidates;
      },
      async probe(): Promise<boolean> {
        return true;
      },
    };

    const embed = {
      embedQuery: async (_text: string) => [0.1, 0.2],
      embedDocument: async (_text: string) => [0.1, 0.2],
      embedBatch: async (texts: string[]) => texts.map(() => [0.1, 0.2]),
    };

    const cfg = {
      enabled: true,
      agents: ["*"],
      ignoreAgents: [],
      maxResults: 5,
      minScore: 0.1,
      queryMessageCount: 2,
      maxInjectionTokens: 2000,
      weights: {
        sources: { capture: 1.5, memory: 1.0, sessions: 0.5, reference: 1.0 },
        paths: {},
        pathPatterns: { mistakes: 1.6 },
      },
      ftsEnabled: false,
      queryExpansion: { enabled: false },
    } as unknown as AutoRecallConfig;

    const handler = createAutoRecallHandler({
      cfg,
      backend,
      embed,
      reranker,
    });

    const result = await handler(
      {
        prompt: "test",
        messages: [{ role: "user", content: "how did the firmware update go yesterday" }],
      },
      { agentId: "test-agent" },
    );

    // The handler must produce output for the pipeline to be exercised.
    expect(result).toBeDefined();
    expect(captured).not.toBeNull();

    // Contract: the reranker receives candidates sorted by score descending
    // (its gate reads the first 5 positions as the top candidates; RRF fusion
    // uses array position as the vector rank).
    const scores = captured!.map((r) => r.score);
    for (let i = 1; i < scores.length; i++) {
      expect(scores[i]!).toBeLessThanOrEqual(scores[i - 1]!);
    }
    // Concretely: the boosted mistake chunk (highest final score) must be first.
    expect(captured![0]!.chunk.id).toBe("mistake-m");
  });
});
