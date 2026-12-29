FROM node:22-alpine
WORKDIR /app
RUN apk add --no-cache openssl
COPY prisma ./prisma
COPY package.json ./
RUN npm install --omit=dev
COPY tsconfig.json ./
COPY src ./src
RUN npm install --include=dev && npm run generate && npm run build && npm prune --omit=dev
EXPOSE 3000
CMD ["sh", "-c", "npm run migrate && node dist/index.js"]
