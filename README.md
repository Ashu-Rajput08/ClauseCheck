# ClauseCheck

Ask questions about the approved Avenor employee policy manual. Each employee runs the website, PostgreSQL and the document index on their own computer. The app uses that computer's Ollama. Accounts and chats stay on that installation and do not sync between computers.

## First-time setup

1. Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/) with Linux containers and [Ollama](https://ollama.com/download) on your computer. Keep both running. Docker builds the React frontend and FastAPI backend for you.
2. Download and extract the GitHub ZIP or clone this repository. Open a terminal in the folder containing `docker-compose.yml`.
3. Download both models on your computer. Run these commands outside Docker.

   ```sh
   ollama pull qwen2.5-coder:7b
   ollama pull nomic-embed-text:latest
   ollama list
   ```

4. Create a folder named `data` beside `docker-compose.yml`. Get the approved PDF separately from your administrator and save it as `data/Avenor_Employee_Policy_Manual.pdf`. The app checks the exact edition at startup. The PDF is mounted read-only and excluded from Git and the Docker image.
5. Start the website.

   ```sh
   docker compose up --build -d
   ```

6. The first run builds the search index and may take several minutes. Open [the readiness check](http://127.0.0.1:8001/ready) and check that PostgreSQL, ChromaDB and Ollama are ready. Then open [ClauseCheck](http://127.0.0.1:8001/) and create a local account.

## Daily use

- Start Docker Desktop and Ollama, then run `docker compose up -d` from the same folder.
- Stop the website with `docker compose down`. Docker keeps your accounts, chats, database password and search index in local volumes. **Avoid `docker compose down -v`**, which deletes those volumes.
- After updating the code, run `docker compose up --build -d`.

## Troubleshooting

- **Ollama unavailable** — Run `ollama list` and check both model names. Docker Desktop connects to the host using [host.docker.internal](https://docs.docker.com/desktop/features/networking/) on port 11434. Keep Ollama local. This setup targets Docker Desktop, and standalone Linux Docker Engine may require separate networking configuration.
- **Port 8001 in use** — In PowerShell run `$env:CLAUSECHECK_PORT='8012'`, then run `docker compose up -d` and open [port 8012](http://127.0.0.1:8012/).
- **Missing PDF** — Check the filename and folder. For a different location, set `$env:CLAUSECHECK_MANUAL='C:/Documents/Avenor_Employee_Policy_Manual.pdf'` in PowerShell before starting Compose.
- **Startup failed** — Run `docker compose ps -a` and `docker compose logs --tail 50`. After fixing the issue, run `docker compose up -d` again.

The website listens only on this computer. PostgreSQL has no published port. Compose creates a database password automatically. Never upload the manual, credentials or Docker volumes to GitHub.
