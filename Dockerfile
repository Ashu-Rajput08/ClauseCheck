FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home appuser
COPY *.py ./
COPY backend/ ./backend/
COPY --from=ui /ui/dist ./frontend/dist
RUN mkdir -p data chroma_db backend/.local && chown appuser data chroma_db backend/.local
USER appuser
CMD ["python", "-m", "backend.server"]
