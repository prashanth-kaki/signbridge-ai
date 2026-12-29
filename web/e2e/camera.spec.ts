import { test, expect } from '@playwright/test';
import { randomUUID } from 'node:crypto';
test('register, log in and recognize a prepared sign through the live service', async ({
  page,
}) => {
  test.skip(
    !process.env.P4_CAMERA,
    'Set P4_CAMERA to a consented Y4M test clip',
  );
  const email = randomUUID() + '@example.invalid',
    password = randomUUID();
  const button = (name: string) =>
    page.getByRole('button', { name, exact: true });
  const enter = async (action: string) => {
    await page.locator('#email').fill(email);
    await page.locator('#password').fill(password);
    await button(action).click();
    await expect(button('Sign out')).toBeVisible();
  };
  await page.goto('/');
  await button('Create account').click();
  await enter('Create account');
  try {
    await button('Sign out').click();
    await enter('Sign in');
    await expect(button('Enable camera')).toBeDisabled();
    await page.locator('.consent input').check();
    await button('Enable camera').click();
    await button('Start sign').click();
    await expect(page.locator('.meter')).toBeVisible();
    await page.waitForFunction(
      () =>
        Number(document.querySelector('progress')?.value) >= 15 ||
        !document.querySelector('progress'),
    );
    const response = page.waitForResponse((r) =>
      r.url().endsWith('/api/predict'),
    );
    if (await button('Finish sign').isVisible())
      await button('Finish sign').click();
    const r = await response;
    expect(r.status()).toBe(200);
    const payload = r.request().postDataJSON();
    expect(Object.keys(payload).sort()).toEqual(['frames', 'vocab_version']);
    expect(payload.frames).toHaveLength(32);
    expect(payload.frames.every((f: number[]) => f.length === 149)).toBe(true);
    const result = await r.json();
    await expect(page.locator('.match')).toHaveCount(3);
    await expect(page.locator('.sentence span')).toHaveCount(
      result.is_confident ? 1 : 0,
    );
    await page.locator('.match').nth(1).press('Enter');
    await expect(page.locator('.sentence span')).toHaveText([
      result.top_k[1].label,
    ]);
    await button('Undo').click();
    await expect(page.locator('.sentence span')).toHaveCount(0);
    await button('Detect one sign').click();
    await expect(page.locator('.match')).toHaveCount(3);
    await button('Try again').click();
    const revoked = page.waitForResponse((r) =>
      r.url().endsWith('/api/consent'),
    );
    await button('Turn off camera').click();
    expect((await revoked).status()).toBe(204);
    expect((await (await page.request.get('/api/me')).json()).camera).toBe(
      false,
    );
    await expect(page.locator('video')).toHaveJSProperty('srcObject', null);
    await button('Display settings').click();
    const saved = page.waitForResponse((r) =>
      r.url().endsWith('/api/settings'),
    );
    await page.getByLabel('Large text').check();
    expect((await saved).status()).toBe(204);
    await expect(page.locator('.app')).toHaveClass(/large/);
    await page.reload();
    await expect(page.locator('.app')).toHaveClass(/large/);
    await expect(button('Enable camera')).toBeDisabled();
    await page.setViewportSize({ width: 375, height: 720 });
    await button('తెలుగు').click();
    await expect(page.locator('html')).toHaveAttribute('lang', 'te');
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(375);
  } finally {
    const removed = await page.request.delete('/api/me', {
      headers: { 'X-SignBridge': '1' },
    });
    expect(removed.status()).toBe(204);
    expect((await page.request.get('/api/me')).status()).toBe(401);
  }
});
