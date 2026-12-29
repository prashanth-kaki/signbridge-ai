import { describe, it, expect, vi, afterEach } from 'vitest';
import request from 'supertest';
import { app } from '../src/app.js';
import { authenticate, session, consent } from '../src/store.js';

vi.mock('../src/store.js', () => ({
  authenticate: vi.fn(),
  session: vi.fn(),
  consent: vi.fn(),
  duration: 60000,
  digest: vi.fn(),
  db: { session: { deleteMany: vi.fn() }, user: { delete: vi.fn() } },
}));
const headers = { 'X-SignBridge': '1', Cookie: 'sb_session=test' };
const post = (path: string) =>
  request(app)
    .post('/api/' + path)
    .set(headers);
const body = {
  vocab_version: 'v1',
  frames: Array.from({ length: 32 }, () => Array(149).fill(0)),
};
const result = {
  top_k: ['one', 'two', 'three'].map((label, i) => ({
    label,
    confidence: 0.4 - i * 0.1,
  })),
  is_confident: false,
  threshold: 0.6,
  model_version: 'test',
  latency_ms: 2,
};
const active = {
  digest: 'digest',
  userId: 'id',
  camera: true,
  user: { email: 'test@example.invalid', settings: null },
};
afterEach(() => {
  vi.resetAllMocks();
  vi.unstubAllGlobals();
});

describe('accounts and permission', () => {
  it('restricts origins, mutation headers and registration fields', async () => {
    await post('auth/register')
      .set('Origin', 'https://other.invalid')
      .send({})
      .expect(403);
    await request(app).post('/api/auth/register').send({}).expect(403);
    await post('auth/register')
      .send({ email: 'bad', password: 'abc' })
      .expect(422);
    expect(authenticate).not.toHaveBeenCalled();
  });
  it('sets secure cookies only for successful authentication', async () => {
    const account = {
      email: 'example@example.invalid',
      password: 'unit-test-only',
    };
    vi.mocked(authenticate)
      .mockResolvedValueOnce(null)
      .mockResolvedValueOnce('test');
    await post('auth/login').send(account).expect(401);
    const response = await post('auth/login').send(account).expect(200);
    expect(response.headers['set-cookie'][0]).toMatch(
      /HttpOnly; Secure; SameSite=Strict/i,
    );
    expect(response.body).toEqual({ authenticated: true });
  });
  it('requires an active session and explicit camera permission', async () => {
    await request(app).get('/api/me').expect(401);
    await request(app)
      .post('/api/predict')
      .set('X-SignBridge', '1')
      .send(body)
      .expect(401);
    vi.mocked(session).mockResolvedValue({ ...active, camera: false });
    await post('predict').send(body).expect(403);
    await post('consent').send({ type: 'camera', granted: 'true' }).expect(422);
    await post('consent').send({ type: 'camera', granted: false }).expect(204);
    expect(consent).toHaveBeenCalledWith('id', 'digest', false);
  });
});
describe('landmark proxy', () => {
  it('rejects extra media, bad frames, invalid flags and large bodies before forwarding', async () => {
    vi.mocked(session).mockResolvedValue(active);
    const send = vi.fn();
    vi.stubGlobal('fetch', send);
    for (const input of [
      { ...body, video: 'no' },
      { ...body, frames: [] },
      { ...body, vocab_version: 'other' },
    ]) {
      await post('predict').send(input).expect(422);
    }
    const invalid = structuredClone(body);
    invalid.frames[0][63] = 2;
    await post('predict').send(invalid).expect(422);
    await post('predict')
      .send({ media: 'x'.repeat(525000) })
      .expect(413);
    expect(send).not.toHaveBeenCalled();
  });
  it('forwards just the v1 contract and preserves uncertainty', async () => {
    vi.mocked(session).mockResolvedValue(active);
    const send = vi.fn().mockResolvedValue(Response.json(result));
    vi.stubGlobal('fetch', send);
    const response = await post('predict').send(body).expect(200);
    expect(response.body).toEqual(result);
    const [url, init] = send.mock.calls[0];
    expect(url.pathname).toBe('/v1/predict');
    expect(JSON.parse(init.body)).toEqual(body);
    expect(init.headers).toEqual({ 'content-type': 'application/json' });
  });
  it('fails safely for missing models, inconsistent confidence, timeout and overload', async () => {
    vi.mocked(session).mockResolvedValue(active);
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(new Response(null, { status: 503 }))
        .mockResolvedValueOnce(Response.json({ ...result, is_confident: true }))
        .mockRejectedValueOnce(new DOMException('timeout', 'TimeoutError'))
        .mockResolvedValueOnce(new Response(null, { status: 429 })),
    );
    for (const status of [503, 502, 504, 429])
      await post('predict').send(body).expect(status);
  });
});
