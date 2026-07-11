import express from "express";

const app = express();
app.use(express.json());

const base = {
  id: "chatcmpl-mock",
  object: "chat.completion.chunk",
  created: 0,
  model: "gpt-4o-mini",
};

app.post("/v1/chat/completions", async (_req, res) => {
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.flushHeaders?.();

  const send = (obj: unknown) => res.write(`data: ${JSON.stringify(obj)}\n\n`);

  for (let i = 1; i <= 20; i++) {
    if (res.destroyed) return;
    const delta =
      i === 1
        ? { role: "assistant", content: `${i}\n` }
        : { content: `${i}\n` };
    send({ ...base, choices: [{ index: 0, delta, finish_reason: null }] });
    await new Promise((r) => setTimeout(r, 200));
  }
  send({ ...base, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] });
  send({
    ...base,
    choices: [],
    usage: { prompt_tokens: 21, completion_tokens: 40, total_tokens: 61 },
  });
  res.write("data: [DONE]\n\n");
  res.end();
});

const port = Number(process.env.MOCK_PORT ?? 3178);
app.listen(port, () => console.log(`mock upstream on :${port}`));
