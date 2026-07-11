import express from "express";
import {
  classifyError,
  createCompletion,
  SAFE_MESSAGE,
  UpstreamExhaustedError,
} from "./resilient-client.js";
import { streamChatHandler } from "./stream-route.js";

const app = express();
app.use(express.json({ limit: "1mb" }));

const statusFor: Record<string, number> = {
  rate_limited: 429,
  quota_exhausted: 503,
  invalid_request: 400,
  auth: 500,
};

app.post("/v1/chat", async (req, res) => {
  const { messages, profile } = req.body ?? {};
  if (!Array.isArray(messages) || messages.length === 0) {
    res.status(400).json({ error: "messages[] is required" });
    return;
  }
  try {
    const { completion, model } = await createCompletion({
      messages,
      profile: profile === "background" ? "background" : "interactive",
    });
    res.json({
      model,
      text: completion.choices[0]?.message?.content ?? "",
      usage: completion.usage,
    });
  } catch (err) {
    const cls = classifyError(
      err instanceof UpstreamExhaustedError ? err.lastError : err,
    );
    res.status(statusFor[cls] ?? 502).json({
      error: SAFE_MESSAGE[cls],
      retryable: cls === "retryable" || cls === "rate_limited",
    });
  }
});

app.post("/v1/chat/stream", streamChatHandler);

app.get("/healthz", (_req, res) => {
  res.json({ ok: true });
});

const port = Number(process.env.PORT ?? 3001);
app.listen(port, () => console.log(`listening on :${port}`));
