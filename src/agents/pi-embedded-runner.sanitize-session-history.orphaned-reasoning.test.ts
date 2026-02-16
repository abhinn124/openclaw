import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as helpers from "./pi-embedded-helpers.js";
import {
  makeInMemorySessionManager,
  makeModelSnapshotEntry,
} from "./pi-embedded-runner.sanitize-session-history.test-harness.js";

type SanitizeSessionHistory =
  typeof import("./pi-embedded-runner/google.js").sanitizeSessionHistory;
let sanitizeSessionHistory: SanitizeSessionHistory;

vi.mock("./pi-embedded-helpers.js", async () => {
  const actual = await vi.importActual("./pi-embedded-helpers.js");
  return {
    ...actual,
    isGoogleModelApi: vi.fn().mockReturnValue(false),
    sanitizeSessionMessagesImages: vi.fn().mockImplementation(async (msgs) => msgs),
  };
});

describe("sanitizeSessionHistory – orphaned OpenAI reasoning blocks", () => {
  beforeEach(async () => {
    vi.resetAllMocks();
    vi.mocked(helpers.isGoogleModelApi).mockReturnValue(false);
    vi.mocked(helpers.sanitizeSessionMessagesImages).mockImplementation(async (msgs) => msgs);
    ({ sanitizeSessionHistory } = await import("./pi-embedded-runner/google.js"));
  });

  it("strips orphaned reasoning blocks even when the OpenAI model has not changed", async () => {
    // Scenario: GPT-5.2 session, stream interrupted after reasoning block but
    // before the paired text/function_call. Same model on next run.
    const sessionEntries = [
      makeModelSnapshotEntry({
        provider: "openai",
        modelApi: "openai-responses",
        modelId: "gpt-5.2",
      }),
    ];
    const sessionManager = makeInMemorySessionManager(sessionEntries);

    // An assistant message with only a thinking block (orphaned — no following text/toolCall)
    const orphanedMessages: AgentMessage[] = [
      { role: "user", content: "hello" },
      {
        role: "assistant",
        content: [
          {
            type: "thinking",
            thinking: "internal reasoning",
            thinkingSignature: JSON.stringify({
              id: "rs_orphaned_test",
              type: "reasoning",
            }),
          },
        ],
        stopReason: "error",
      } as unknown as AgentMessage,
    ];

    const result = await sanitizeSessionHistory({
      messages: orphanedMessages,
      modelApi: "openai-responses",
      provider: "openai",
      modelId: "gpt-5.2",
      sessionManager,
      sessionId: "test-session",
    });

    // The orphaned assistant message should be stripped (thinking block removed,
    // empty content → message dropped)
    expect(result).toHaveLength(1);
    expect(result[0]?.role).toBe("user");
  });

  it("preserves reasoning blocks that have a following text block (same model)", async () => {
    const sessionEntries = [
      makeModelSnapshotEntry({
        provider: "openai",
        modelApi: "openai-responses",
        modelId: "gpt-5.2",
      }),
    ];
    const sessionManager = makeInMemorySessionManager(sessionEntries);

    const validMessages: AgentMessage[] = [
      { role: "user", content: "hello" },
      {
        role: "assistant",
        content: [
          {
            type: "thinking",
            thinking: "internal reasoning",
            thinkingSignature: JSON.stringify({
              id: "rs_valid_test",
              type: "reasoning",
            }),
          },
          { type: "text", text: "Hello!" },
        ],
        stopReason: "stop",
      } as unknown as AgentMessage,
    ];

    const result = await sanitizeSessionHistory({
      messages: validMessages,
      modelApi: "openai-responses",
      provider: "openai",
      modelId: "gpt-5.2",
      sessionManager,
      sessionId: "test-session",
    });

    // Both messages preserved — reasoning block has a following text block
    expect(result).toHaveLength(2);
    const assistant = result[1] as { content: Array<{ type: string }> };
    expect(assistant.content.some((b) => b.type === "thinking")).toBe(true);
    expect(assistant.content.some((b) => b.type === "text")).toBe(true);
  });

  it("preserves reasoning blocks that have a following toolCall (same model)", async () => {
    const sessionEntries = [
      makeModelSnapshotEntry({
        provider: "openai",
        modelApi: "openai-responses",
        modelId: "gpt-5.2",
      }),
    ];
    const sessionManager = makeInMemorySessionManager(sessionEntries);

    const validMessages: AgentMessage[] = [
      { role: "user", content: "hello" },
      {
        role: "assistant",
        content: [
          {
            type: "thinking",
            thinking: "I should call a tool",
            thinkingSignature: JSON.stringify({
              id: "rs_toolcall_test",
              type: "reasoning",
            }),
          },
          {
            type: "toolCall",
            id: "call_abc|fc_abc",
            name: "read",
            arguments: {},
          },
        ],
        stopReason: "toolUse",
      } as unknown as AgentMessage,
    ];

    const result = await sanitizeSessionHistory({
      messages: validMessages,
      modelApi: "openai-responses",
      provider: "openai",
      modelId: "gpt-5.2",
      sessionManager,
      sessionId: "test-session",
    });

    // Both messages preserved — reasoning block has a following toolCall
    expect(result).toHaveLength(2);
    const assistant = result[1] as { content: Array<{ type: string }> };
    expect(assistant.content.some((b) => b.type === "thinking")).toBe(true);
    expect(assistant.content.some((b) => b.type === "toolCall")).toBe(true);
  });

  it("does not strip reasoning for non-OpenAI providers (same model, no change)", async () => {
    const sessionEntries = [
      makeModelSnapshotEntry({
        provider: "anthropic",
        modelApi: "anthropic-messages",
        modelId: "claude-opus-4-6",
      }),
    ];
    const sessionManager = makeInMemorySessionManager(sessionEntries);

    // Anthropic thinking blocks have base64 signatures, not rs_ JSON
    const messages: AgentMessage[] = [
      { role: "user", content: "hello" },
      {
        role: "assistant",
        content: [
          {
            type: "thinking",
            thinking: "internal reasoning",
            thinkingSignature: "EuABCkYI...", // base64, not rs_ JSON
          },
        ],
        stopReason: "error",
      } as unknown as AgentMessage,
    ];

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "anthropic-messages",
      provider: "anthropic",
      modelId: "claude-opus-4-6",
      sessionManager,
      sessionId: "test-session",
    });

    // Should NOT strip — downgradeOpenAIReasoningBlocks only applies to OpenAI
    expect(result).toHaveLength(2);
  });
});
