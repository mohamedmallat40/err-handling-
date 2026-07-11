import { EventEmitter } from "node:events";
import type { Request, Response } from "express";
import {
  classifyError,
  getClient,
  requestIdOf,
  SAFE_MESSAGE,
} from "./resilient-client.js";

const FIRST_TOKEN_TIMEOUT = 10000;
const HEARTBEAT_INTERVAL = 15000;
const DETACH_GRACE = 30000;
const REPLAY_TTL = 5 * 60000;

export type StopReason =
  | "complete"
  | "max_tokens"
  | "content_filter"
  | "tool_calls"
  | "client_abort";

type StreamEvent =
  | { type: "delta"; text: string }
  | {
      type: "done";
      stopReason: StopReason;
      usage: { inputTokens: number; outputTokens: number } | null;
    }
  | { type: "error"; message: string; retryable: boolean };

function mapStopReason(reason: string): StopReason {
  if (reason === "length") return "max_tokens";
  if (reason === "content_filter") return "content_filter";
  if (reason === "tool_calls") return "tool_calls";
  return "complete";
}

class ReplayBuffer {
  events: { id: number; payload: StreamEvent }[] = [];
  emitter = new EventEmitter();
  terminal = false;

  push(id: number, payload: StreamEvent) {
    this.events.push({ id, payload });
    if (payload.type === "done" || payload.type === "error")
      this.terminal = true;
    this.emitter.emit("event", { id, payload });
  }
}

const buffers = new Map<string, { buf: ReplayBuffer; expiresAt: number }>();

setInterval(() => {
  const now = Date.now();
  for (const [k, v] of buffers) if (v.expiresAt < now) buffers.delete(k);
}, 60000).unref();

class SseWriter {
  private hb: NodeJS.Timeout;
  private closed = false;

  constructor(public res: Response) {
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.setHeader("X-Accel-Buffering", "no");
    res.flushHeaders?.();
    this.hb = setInterval(() => this.raw(": hb\n\n"), HEARTBEAT_INTERVAL);
  }

  writeFrame(id: number, payload: StreamEvent) {
    this.raw(`id: ${id}\ndata: ${JSON.stringify(payload)}\n\n`);
  }

  private raw(s: string) {
    if (!this.closed && !this.res.writableEnded && !this.res.destroyed)
      this.res.write(s);
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    clearInterval(this.hb);
    if (!this.res.writableEnded) this.res.end();
  }
}

function attachAndReplay(sse: SseWriter, buf: ReplayBuffer, afterId: number) {
  for (const e of buf.events)
    if (e.id > afterId) sse.writeFrame(e.id, e.payload);
  if (buf.terminal) return Promise.resolve();
  return new Promise<void>((resolve) => {
    const finish = () => {
      buf.emitter.off("event", onEvent);
      resolve();
    };
    const onEvent = (e: { id: number; payload: StreamEvent }) => {
      sse.writeFrame(e.id, e.payload);
      if (buf.terminal) finish();
    };
    buf.emitter.on("event", onEvent);
    sse.res.once("close", finish);
  });
}

export async function streamChatHandler(req: Request, res: Response) {
  const body = req.body ?? {};
  const streamId =
    typeof body.streamId === "string" && body.streamId
      ? body.streamId
      : undefined;
  const resumeAfter =
    Number(req.header("last-event-id") ?? body.lastEventId ?? 0) || 0;

  const existing = streamId ? buffers.get(streamId) : undefined;
  if (existing) {
    const sse = new SseWriter(res);
    await attachAndReplay(sse, existing.buf, resumeAfter);
    sse.close();
    return;
  }

  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    res.status(400).json({ error: "messages[] is required" });
    return;
  }

  const sse = new SseWriter(res);
  const buf = streamId ? new ReplayBuffer() : null;
  if (streamId && buf)
    buffers.set(streamId, { buf, expiresAt: Date.now() + REPLAY_TTL });

  let eventId = 0;
  const emit = (payload: StreamEvent) => {
    const id = ++eventId;
    buf?.push(id, payload);
    sse.writeFrame(id, payload);
  };

  const ac = new AbortController();
  let clientGone = false;
  let graceTimer: NodeJS.Timeout | undefined;
  const onClose = () => {
    clientGone = true;
    graceTimer = setTimeout(
      () => ac.abort("client_gone"),
      buf ? DETACH_GRACE : 0,
    );
  };
  res.on("close", onClose);

  const watchdog = setTimeout(
    () => ac.abort("first_token_timeout"),
    FIRST_TOKEN_TIMEOUT,
  );

  let text = "";
  let stopReason: StopReason = "complete";
  let usage: { prompt_tokens: number; completion_tokens: number } | undefined;

  try {
    const stream = await getClient().chat.completions.create(
      {
        model: body.model ?? "gpt-4o-mini",
        messages: body.messages,
        stream: true,
        stream_options: { include_usage: true },
      },
      { signal: ac.signal, timeout: 60000, maxRetries: 2 },
    );

    let first = true;
    for await (const chunk of stream) {
      if (first) {
        clearTimeout(watchdog);
        first = false;
      }
      if (chunk.usage) usage = chunk.usage;
      const choice = chunk.choices[0];
      if (choice?.delta?.content) {
        text += choice.delta.content;
        emit({ type: "delta", text: choice.delta.content });
      }
      if (choice?.finish_reason)
        stopReason = mapStopReason(choice.finish_reason);
    }

    emit({
      type: "done",
      stopReason,
      usage: usage
        ? {
            inputTokens: usage.prompt_tokens,
            outputTokens: usage.completion_tokens,
          }
        : null,
    });
  } catch (err) {
    if (ac.signal.aborted) {
      if (ac.signal.reason === "first_token_timeout") {
        emit({
          type: "error",
          message: "The model did not start responding in time, please retry.",
          retryable: true,
        });
      } else {
        stopReason = "client_abort";
        emit({ type: "done", stopReason, usage: null });
      }
    } else {
      const cls = classifyError(err);
      console.error(
        `stream failed (${cls}) req=${requestIdOf(err) ?? "-"}: ${(err as Error)?.message}`,
      );
      emit({
        type: "error",
        message: SAFE_MESSAGE[cls],
        retryable:
          cls === "retryable" || cls === "rate_limited" || cls === "unknown",
      });
    }
  } finally {
    clearTimeout(watchdog);
    if (graceTimer) clearTimeout(graceTimer);
    res.off("close", onClose);
    sse.close();
    if (text)
      console.log(
        `turn done stop=${stopReason} chars=${text.length}${clientGone ? " client_gone" : ""}`,
      );
  }
}
