import express, {
  type Response,
  type Request,
  type ErrorRequestHandler,
} from 'express';
import { rateLimit } from 'express-rate-limit';
import helmet from 'helmet';
import { parse } from 'cookie';
import { z } from 'zod';
import { fileURLToPath } from 'node:url';
import {
  authenticate,
  session,
  consent,
  db,
  duration,
  digest,
} from './store.js';
import { clip, predict } from './predict.js';

export const app = express();
const name = 'sb_session';
const options = {
  secure: true,
  httpOnly: true,
  sameSite: 'strict' as const,
  path: '/',
};
function token(req: Request) {
  return parse(req.headers.cookie ?? '')[name] ?? '';
}
function fail(res: Response, status: number, error: string, message: string) {
  return res.status(status).json({ error, message });
}
const limit = (max: number) =>
  rateLimit({
    windowMs: 60000,
    limit: max,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: 'rate_limited', message: 'Try again in a minute.' },
  });
const credentials = z
  .object({
    email: z.string().trim().email().max(254).toLowerCase(),
    password: z.string().min(10).max(128),
  })
  .strict();
const preferences = z
  .object({
    language: z.enum(['en', 'te']),
    textSize: z.enum(['normal', 'large']),
    highContrast: z.boolean(),
  })
  .strict();
const permission = z
  .object({ type: z.literal('camera'), granted: z.boolean() })
  .strict();

app.use(helmet());
app.get('/health', (_req, res) =>
  res.json({ status: 'ok', service: 'server' }),
);
app.use('/api', (req, res, next) => {
  res.set('Cache-Control', 'no-store');
  const origin = req.get('origin');
  if (
    (origin &&
      origin !== (process.env.WEB_ORIGIN ?? 'http://localhost:5173')) ||
    (req.method !== 'GET' && req.get('X-SignBridge') !== '1')
  ) {
    return fail(res, 403, 'forbidden', 'Use the SignBridge application.');
  }
  next();
});
app.use('/api/auth', limit(15));
app.use('/api/predict', limit(60));
app.use(express.json({ limit: '512kb', inflate: false }));
for (const action of ['register', 'login']) {
  app.post('/api/auth/' + action, async (req, res) => {
    const parsed = credentials.safeParse(req.body);
    if (!parsed.success)
      return fail(
        res,
        422,
        'invalid_credentials',
        'Check the email and password format.',
      );
    const { email, password } = parsed.data;
    const key = await authenticate(email, password, action === 'register');
    if (!key)
      return fail(res, 401, 'invalid_login', 'Incorrect email or password.');
    res
      .cookie(name, key, { ...options, maxAge: duration })
      .status(action === 'register' ? 201 : 200)
      .json({ authenticated: true });
  });
}
app.post('/api/auth/logout', async (req, res) => {
  await db.session.deleteMany({ where: { digest: digest(token(req)) } });
  res.clearCookie(name, options).sendStatus(204);
});
app.use('/api', async (req, res, next) => {
  const key = token(req);
  const active = key && (await session(key));
  if (!active) return fail(res, 401, 'unauthenticated', 'Please sign in.');
  res.locals.active = active;
  next();
});
type Active = NonNullable<Awaited<ReturnType<typeof session>>>;
const active = (res: Response): Active => res.locals.active;
app.get('/api/me', (_req, res) =>
  res.json({ ...active(res).user, camera: active(res).camera }),
);
app.delete('/api/me', async (_req, res) => {
  await db.user.delete({ where: { id: active(res).userId } });
  res.clearCookie(name, options).sendStatus(204);
});
app.put('/api/settings', async (req, res) => {
  const settings = preferences.safeParse(req.body);
  if (!settings.success)
    return fail(res, 422, 'invalid_settings', 'Invalid preferences.');
  await db.userSettings.update({
    where: { userId: active(res).userId },
    data: settings.data,
  });
  res.sendStatus(204);
});
app.post('/api/consent', async (req, res) => {
  const parsed = permission.safeParse(req.body);
  if (!parsed.success)
    return fail(res, 422, 'invalid_consent', 'Expected camera permission.');
  const { userId, digest } = active(res);
  await consent(userId, digest, parsed.data.granted);
  res.sendStatus(204);
});
app.get('/api/holistic.task', (_req, res) => {
  res.sendFile(
    process.env.HOLISTIC_MODEL_PATH ??
      fileURLToPath(
        new URL('../../data/models/holistic_landmarker.task', import.meta.url),
      ),
    (err) => {
      if (err && !res.headersSent)
        fail(res, 503, 'model_not_loaded', 'Landmark model unavailable.');
    },
  );
});
app.post('/api/predict', async (req, res) => {
  if (!active(res).camera)
    return fail(res, 403, 'consent_required', 'Camera consent is required.');
  const parsed = clip.safeParse(req.body);
  if (!parsed.success)
    return fail(res, 422, 'invalid_input', 'Expected v1 landmarks.');
  try {
    const prediction = await predict(parsed.data);
    if (prediction === 503)
      return fail(
        res,
        503,
        'model_not_loaded',
        'Prediction model unavailable.',
      );
    if (prediction === 429)
      return fail(res, 429, 'rate_limited', 'Try again later.');
    res.json(prediction);
  } catch (err) {
    if (err instanceof Error && err.name === 'TimeoutError')
      return fail(res, 504, 'timeout', 'Prediction timed out.');
    return fail(res, 502, 'ml_unavailable', 'Prediction unavailable.');
  }
});
const errors: ErrorRequestHandler = (err, _req, res, _next) => {
  if (res.headersSent) return _next(err);
  if (err.code === 'P2002')
    return fail(res, 409, 'account_exists', 'Unable to create this account.');
  if (err.status === 413)
    return fail(res, 413, 'too_large', 'Request too large.');
  if (err.status >= 400 && err.status < 500)
    return fail(res, 400, 'invalid_input', 'Invalid request.');
  return fail(res, 500, 'server_error', 'Service unavailable.');
};
app.use(errors);
