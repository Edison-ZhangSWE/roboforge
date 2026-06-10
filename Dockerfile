# Stage 1: build the dashboard
FROM node:22-slim AS dashboard
WORKDIR /build
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

# Stage 2: python runtime serving API + built dashboard
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-cache-dir .
COPY --from=dashboard /build/dist dashboard/dist

EXPOSE 8000
CMD ["roboforge", "serve", "--host", "0.0.0.0", "--port", "8000"]
