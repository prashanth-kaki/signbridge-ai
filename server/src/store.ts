import { PrismaClient } from '@prisma/client';
import { createHash, randomBytes } from 'node:crypto';
import { hash, verify, argon2id } from 'argon2';

export const db = new PrismaClient();
export const duration = 8 * 3600 * 1000;
export const digest = (token: string) =>
  createHash('sha256').update(token).digest('hex');

export async function authenticate(
  email: string,
  password: string,
  register: boolean,
) {
  const user = register
    ? await db.user.create({
        data: {
          email,
          passwordHash: await hash(password, { type: argon2id }),
          settings: { create: {} },
        },
      })
    : await db.user.findUnique({ where: { email } });
  if (!user || (!register && !(await verify(user.passwordHash, password))))
    return null;
  const token = randomBytes(32).toString('hex');
  await db.session.deleteMany({ where: { expires: { lt: new Date() } } });
  await db.session.create({
    data: {
      digest: digest(token),
      userId: user.id,
      expires: new Date(Date.now() + duration),
    },
  });
  return token;
}

export async function session(token: string) {
  return db.session.findFirst({
    where: { digest: digest(token), expires: { gt: new Date() } },
    select: {
      digest: true,
      userId: true,
      camera: true,
      user: {
        select: {
          email: true,
          settings: {
            select: { language: true, highContrast: true, textSize: true },
          },
        },
      },
    },
  });
}

export async function consent(userId: string, key: string, granted: boolean) {
  await db.$transaction([
    db.consent.create({ data: { userId, type: 'camera', granted } }),
    db.session.updateMany({
      where: granted ? { userId, digest: key } : { userId },
      data: { camera: granted },
    }),
  ]);
}
