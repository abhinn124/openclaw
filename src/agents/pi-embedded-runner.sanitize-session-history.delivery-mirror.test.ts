import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { SessionManager } from "@mariozechner/pi-coding-agent";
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

describe("sanitizeSessionHistory – delivery-mirror filtering", () => {
  beforeEach(async () => {
    vi.resetAllMocks();
    vi.mocked(helpers.isGoogleModelApi).mockReturnValue(false);
    vi.mocked(helpers.sanitizeSessionMessagesImages).mockImplementation(async (msgs) => msgs);
    ({ sanitizeSessionHistory } = await import("./pi-embedded-runner/google.js"));
  });

  function makeDeliveryMirrorMessage(text = "mirrored text"): AgentMessage {
    return {
      role: "assistant",
      content: [{ type: "text", text }],
      api: "openai-responses",
      provider: "openclaw",
      model: "delivery-mirror",
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    } as unknown as AgentMessage;
  }

  const mockSessionManager = {
    getEntries: vi.fn().mockReturnValue([]),
    appendCustomEntry: vi.fn(),
  } as unknown as SessionManager;

  it("strips delivery-mirror messages from OpenAI responses session history", async () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "hello" },
      makeDeliveryMirrorMessage(),
      { role: "user", content: "world" },
    ];

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "openai-responses",
      provider: "openai",
      sessionManager: mockSessionManager,
      sessionId: "test-session",
    });

    expect(result.map((m) => m.role)).toEqual(["user", "user"]);
    expect(result.every((m) => (m as { model?: string }).model !== "delivery-mirror")).toBe(true);
  });

  it("strips delivery-mirror messages from Anthropic session history", async () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "hello" },
      makeDeliveryMirrorMessage(),
      { role: "user", content: "world" },
    ];

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "anthropic-messages",
      provider: "anthropic",
      sessionManager: mockSessionManager,
      sessionId: "test-session",
    });

    expect(result.every((m) => (m as { model?: string }).model !== "delivery-mirror")).toBe(true);
  });

  it("fixes reasoning pairing when delivery-mirror is between toolUse and toolResult", async () => {
    // This is the exact bug scenario:
    // assistant (toolUse with reasoning) → delivery-mirror → toolResult → assistant (text)
    const assistantToolUse: AgentMessage = {
      role: "assistant",
      api: "openai-responses",
      provider: "openai",
      model: "gpt-5.2",
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "toolUse",
      timestamp: Date.now(),
      content: [
        {
          type: "thinking",
          thinking: "internal reasoning",
          thinkingSignature: JSON.stringify({
            type: "reasoning",
            id: "rs_test123",
            encrypted_content: "...",
          }),
        },
        {
          type: "toolCall",
          id: "call_abc|fc_abc",
          name: "message",
          arguments: { text: "hello" },
        },
      ],
    } as unknown as AgentMessage;

    const deliveryMirror = makeDeliveryMirrorMessage("hello");

    const toolResult: AgentMessage = {
      role: "toolResult",
      toolCallId: "call_abc|fc_abc",
      toolName: "message",
      content: [{ type: "text", text: "sent" }],
      isError: false,
      timestamp: Date.now(),
    } as unknown as AgentMessage;

    const assistantReply: AgentMessage = {
      role: "assistant",
      api: "openai-responses",
      provider: "openai",
      model: "gpt-5.2",
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
      content: [{ type: "text", text: "Message sent!" }],
    } as unknown as AgentMessage;

    const messages: AgentMessage[] = [
      { role: "user", content: "send a message" },
      assistantToolUse,
      deliveryMirror, // ← this breaks the reasoning pairing
      toolResult,
      assistantReply,
      { role: "user", content: "send 10 more" },
    ];

    const sessionEntries = [
      makeModelSnapshotEntry({
        provider: "openai",
        modelApi: "openai-responses",
        modelId: "gpt-5.2",
      }),
    ];
    const sessionManager = makeInMemorySessionManager(sessionEntries);

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "openai-responses",
      provider: "openai",
      modelId: "gpt-5.2",
      sessionManager,
      sessionId: "test-session",
    });

    // delivery-mirror should be stripped, preserving the correct sequence:
    // user → assistant(toolUse) → toolResult → assistant(reply) → user
    const roles = result.map((m) => m.role);
    expect(roles).toEqual(["user", "assistant", "toolResult", "assistant", "user"]);

    // The reasoning block should still be present in the toolUse assistant message
    const toolUseMsg = result[1] as { content: Array<{ type: string }> };
    expect(toolUseMsg.content.some((b) => b.type === "thinking")).toBe(true);
  });

  it("preserves non-delivery-mirror assistant messages", async () => {
    const realAssistant: AgentMessage = {
      role: "assistant",
      content: [{ type: "text", text: "real reply" }],
      api: "openai-responses",
      provider: "openai",
      model: "gpt-5.2",
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    } as unknown as AgentMessage;

    const messages: AgentMessage[] = [{ role: "user", content: "hello" }, realAssistant];

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "openai-responses",
      provider: "openai",
      sessionManager: mockSessionManager,
      sessionId: "test-session",
    });

    expect(result).toHaveLength(2);
    expect(result[1]).toBe(realAssistant);
  });

  it("handles multiple delivery-mirror messages in sequence", async () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "hello" },
      makeDeliveryMirrorMessage("mirror 1"),
      makeDeliveryMirrorMessage("mirror 2"),
      { role: "user", content: "world" },
    ];

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "openai-responses",
      provider: "openai",
      sessionManager: mockSessionManager,
      sessionId: "test-session",
    });

    expect(result.map((m) => m.role)).toEqual(["user", "user"]);
  });

  it("returns original array when no delivery-mirror messages present", async () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "hello" },
      {
        role: "assistant",
        content: [{ type: "text", text: "hi" }],
        api: "openai-responses",
        provider: "openai",
        model: "gpt-5.2",
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: Date.now(),
      } as unknown as AgentMessage,
    ];

    const result = await sanitizeSessionHistory({
      messages,
      modelApi: "openai-responses",
      provider: "openai",
      sessionManager: mockSessionManager,
      sessionId: "test-session",
    });

    expect(result).toHaveLength(2);
  });
});
