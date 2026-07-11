import OpenAI from "openai";

export type ChatMessage = OpenAI.Chat.Completions.ChatCompletionMessageParam;

let client: OpenAI | null = null;

export function getClient() {
  if (!client) client = new OpenAI();
  return client;
}

export type ErrorClass =
  | "retryable"
  | "rate_limited"
  | "quota_exhausted"
  | "invalid_request"
  | "auth"
  | "aborted"
  | "unknown";

export const SAFE_MESSAGE: Record<ErrorClass, string> = {
  retryable: "The model service had a temporary problem, please try again.",
  rate_limited: "Too many requests right now, retry in a moment.",
  quota_exhausted: "Service temporarily unavailable.",
  invalid_request: "The request could not be processed.",
  auth: "Service misconfigured, the team has been notified.",
  aborted: "Request cancelled.",
  unknown: "Something went wrong, please try again.",
};

export function classifyError(err: unknown): ErrorClass {
  if (err instanceof OpenAI.APIUserAbortError) return "aborted";
  if (err instanceof Error && err.name === "AbortError") return "aborted";
  if (err instanceof OpenAI.RateLimitError)
    return err.code === "insufficient_quota"
      ? "quota_exhausted"
      : "rate_limited";
  if (err instanceof OpenAI.AuthenticationError) return "auth";
  if (err instanceof OpenAI.PermissionDeniedError) return "auth";
  if (err instanceof OpenAI.APIConnectionError) return "retryable";
  if (err instanceof OpenAI.APIError) {
    const status = err.status ?? 0;
    if (status === 408 || status === 409 || status >= 500) return "retryable";
    if (status >= 400) return "invalid_request";
  }
  return "unknown";
}

export function requestIdOf(err: unknown): string | undefined {
  const e = err as any;
  return e?.requestID ?? e?.request_id ?? header(e?.headers, "x-request-id");
}

function header(h: any, name: string): string | undefined {
  if (!h) return undefined;
  if (typeof h.get === "function") return h.get(name) ?? undefined;
  return h[name];
}

function backoffMs(attempt: number, err: unknown) {
  const retryAfter = Number(header((err as any)?.headers, "retry-after"));
  if (retryAfter > 0) return retryAfter * 1000;
  const cap = Math.min(8000, 500 * 2 ** attempt);
  return Math.floor(cap / 2 + Math.random() * (cap / 2));
}

function sleep(ms: number, signal?: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted)
      return reject(new DOMException("aborted", "AbortError"));
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(new DOMException("aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export class CircuitBreaker {
  private state: "closed" | "open" | "half_open" = "closed";
  private failures = 0;
  private openedAt = 0;

  constructor(
    private threshold = 5,
    private cooldownMs = 30000,
  ) {}

  canPass() {
    if (
      this.state === "open" &&
      Date.now() - this.openedAt >= this.cooldownMs
    ) {
      this.state = "half_open";
      return true;
    }
    return this.state !== "open";
  }

  recordSuccess() {
    this.state = "closed";
    this.failures = 0;
  }

  recordFailure() {
    if (this.state === "half_open" || ++this.failures >= this.threshold) {
      this.state = "open";
      this.openedAt = Date.now();
      this.failures = 0;
    }
  }
}

const breakers = new Map<string, CircuitBreaker>();

function breakerFor(model: string) {
  let b = breakers.get(model);
  if (!b) {
    b = new CircuitBreaker();
    breakers.set(model, b);
  }
  return b;
}

const rateLimits = new Map<string, { remaining: number; resetAt: number }>();

function trackRateLimits(model: string, headers: Headers) {
  const remaining = Number(headers.get("x-ratelimit-remaining-tokens"));
  if (!Number.isFinite(remaining)) return;
  const resetIn = parseReset(headers.get("x-ratelimit-reset-tokens"));
  rateLimits.set(model, {
    remaining,
    resetAt: resetIn ? Date.now() + resetIn : 0,
  });
}

function throttleWait(model: string, estTokens: number) {
  const rl = rateLimits.get(model);
  if (!rl || rl.remaining >= estTokens) return 0;
  return Math.max(0, rl.resetAt - Date.now());
}

function parseReset(v: string | null) {
  if (!v) return 0;
  const units: Record<string, number> = {
    ms: 1,
    s: 1000,
    m: 60000,
    h: 3600000,
  };
  let ms = 0;
  for (const m of v.matchAll(/(\d+(?:\.\d+)?)(ms|s|m|h)/g))
    ms += Number(m[1]) * units[m[2]];
  return ms;
}

export const PROFILES = {
  interactive: { timeoutMs: 30000, maxAttempts: 2, maxThrottleWaitMs: 1000 },
  background: { timeoutMs: 120000, maxAttempts: 5, maxThrottleWaitMs: 60000 },
} as const;

export type CallProfile = keyof typeof PROFILES;

export class UpstreamExhaustedError extends Error {
  constructor(public lastError: unknown) {
    super("all models and retries exhausted");
    this.name = "UpstreamExhaustedError";
  }
}

interface CompletionOpts {
  messages: ChatMessage[];
  models?: string[];
  profile?: CallProfile;
  estimatedTokens?: number;
  maxTokens?: number;
  signal?: AbortSignal;
}

export async function createCompletion(opts: CompletionOpts) {
  const models = opts.models ?? ["gpt-4o", "gpt-4o-mini"];
  const p = PROFILES[opts.profile ?? "interactive"];
  const estTokens = opts.estimatedTokens ?? 2000;
  let lastError: unknown;

  for (const model of models) {
    const breaker = breakerFor(model);
    if (!breaker.canPass()) {
      console.warn(`breaker open for ${model}, skipping`);
      continue;
    }

    const wait = throttleWait(model, estTokens);
    if (wait > p.maxThrottleWaitMs) {
      console.warn(`rate budget for ${model} resets in ${wait}ms, skipping`);
      lastError = new Error(`rate budget exhausted for ${model}`);
      continue;
    }
    if (wait > 0) await sleep(wait, opts.signal);

    for (let attempt = 0; attempt < p.maxAttempts; attempt++) {
      try {
        const { data, response } = await getClient()
          .chat.completions.create(
            { model, messages: opts.messages, max_tokens: opts.maxTokens },
            { signal: opts.signal, timeout: p.timeoutMs, maxRetries: 0 },
          )
          .withResponse();
        trackRateLimits(model, response.headers);
        breaker.recordSuccess();
        return { completion: data, model };
      } catch (err) {
        lastError = err;
        const cls = classifyError(err);
        console.error(
          `${model} attempt ${attempt + 1} failed (${cls}) req=${requestIdOf(err) ?? "-"}`,
        );
        if (
          cls === "aborted" ||
          cls === "auth" ||
          cls === "quota_exhausted" ||
          cls === "invalid_request"
        )
          throw err;
        breaker.recordFailure();
        if (attempt + 1 < p.maxAttempts)
          await sleep(backoffMs(attempt, err), opts.signal);
      } 
    }
  }

  throw new UpstreamExhaustedError(lastError);
}
