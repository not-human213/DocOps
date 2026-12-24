# Deploying DocOps to Vercel

The root `vercel.json` defines a Vite frontend and a FastAPI backend using Vercel Services. Services are in beta. The browser calls the API under `/api` on the same domain.

## Setup

1. Create a PostgreSQL database with a provider such as Neon. Copy its connection string, preferably the pooled TLS connection URL.
2. In the existing Vercel project, open Settings → Environment Variables and add the following for Production. Add them to Preview too if you want preview deployments to work.

   ```text
   DATABASE_URL=postgresql://...
   GEMINI_API_KEY=your_google_ai_studio_key
   GEMINI_MODEL=gemini-2.5-flash
   VITE_API_BASE_URL=/api
   ```

   Keep the database URL and Gemini key server-side. Do not prefix either with `VITE_`.

3. Commit the new source files and `vercel.json`, then push to the branch connected to Vercel. Never commit `.env` or local databases.
4. Keep the project root at the repository root. Remove any old manual build/output overrides if Vercel reports a Services configuration conflict. Build settings belong to each service in `vercel.json`.
5. After deployment, open `https://YOUR_DOMAIN/api/health`. It should return a JSON object with `status: ok`. Register a new account, upload a small PDF and ask a question to verify database and Gemini access.

The database user needs permission to create tables and indexes. Tables are created on first authenticated use. Local SQLite accounts and Qdrant data are not migrated to PostgreSQL. Create a new cloud account and upload documents again.

## Cloud behavior

- The cloud API stores accounts, sessions, PDF chunks and CSV headers in PostgreSQL. PDF text and questions are sent to Gemini for embedding or generation.
- Cloud retrieval computes cosine similarity over the current user's stored vectors in application memory. This is suitable for small demos. For larger corpora, move retrieval to pgvector or Qdrant Cloud.
- PDF uploads are limited to 3 MiB and 100 chunks. Large uploads can exceed function execution time or Gemini quotas. Use smaller documents.
- CSV uploads currently store headers only. The cloud API does not expose the local MCP server or cross-encoder reranking. The original local backend retains those features.
- The cloud chat endpoint returns the completed answer as an SSE event. It does not stream individual model tokens.
- Public deployments should add rate limiting, abuse protection, monitoring and a retention policy before inviting untrusted users. API usage may incur charges.

## Local development

The original local setup remains available with `uvicorn main:app --reload` and `npm run dev`. Vercel Services can also be tested with `vercel dev` after linking the project and configuring its environment variables.
