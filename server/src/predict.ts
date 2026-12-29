import { z } from 'zod';

const frame = z
  .array(z.number().finite().min(-1e6).max(1e6))
  .length(149)
  .refine((row) =>
    [63, 127].every(
      (f) =>
        row[f] === 1 ||
        (row[f] === 0 && row.slice(f - 63, f).every((v) => v === 0)),
    ),
  );
export const clip = z
  .object({
    vocab_version: z.literal('v1'),
    frames: z.array(frame).min(8).max(90),
  })
  .strict();
const candidate = z.object({
  label: z.string().trim().min(1).max(80),
  confidence: z.number().min(0).max(1),
});
const result = z
  .object({
    top_k: z.array(candidate).length(3),
    is_confident: z.boolean(),
    threshold: z.number().min(0).max(1.01),
    model_version: z.string().min(1),
    latency_ms: z.number().finite().nonnegative(),
  })
  .refine(
    (r) =>
      new Set(r.top_k.map((c) => c.label)).size === 3 &&
      r.top_k.every(
        (c, i) => !i || c.confidence <= r.top_k[i - 1].confidence,
      ) &&
      (!r.is_confident || r.top_k[0].confidence >= r.threshold),
  );

export async function predict(input: z.infer<typeof clip>) {
  const response = await fetch(
    new URL(
      '/v1/predict',
      process.env.ML_SERVICE_URL ?? 'http://127.0.0.1:8000',
    ),
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(input),
      signal: AbortSignal.timeout(8000),
      redirect: 'error',
    },
  );
  if (response.status === 503 || response.status === 429)
    return response.status;
  if (!response.ok) throw Error('Prediction failed');
  return result.parse(await response.json());
}
