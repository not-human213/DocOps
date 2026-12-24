import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ||
  (["localhost", "127.0.0.1"].includes(window.location.hostname) ? "http://localhost:8000" : "/api");
sessionStorage.removeItem("docops_auth"); // Remove credentials saved by older clients.

class SessionExpired extends Error {}

function readableApiError(detail) {
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const field = Array.isArray(item.loc) ? item.loc.at(-1) : "input";
        return `${field}: ${item.msg}`;
      })
      .join(". ");
  }
  return typeof detail === "string" ? detail : "Request failed. Check the entered values.";
}

function toolActivityLabel(tool, state, errorMessage = "") {
  const labels = {
    search_docs: {
      running: "Documents searching…",
      done: "Documents searched",
      error: "Document search failed",
    },
    get_chunk: {
      running: "Loading document chunk…",
      done: "Document chunk loaded",
      error: "Could not load document chunk",
    },
    query_csv: {
      running: "Checking for CSV files…",
      done: "CSV files checked",
      error: "Could not check CSV files",
    },
  };
  const label = labels[tool]?.[state] || (state === "running" ? "Running tool…" : "Tool complete");
  return state === "error" && errorMessage ? `${label}: ${errorMessage}` : label;
}

function applyStreamEvent(message, eventName, payload) {
  if (eventName === "token") {
    return { ...message, answer: message.answer + (payload.text || "") };
  }
  if (eventName === "tool_call") {
    return {
      ...message,
      toolCalls: [
        ...message.toolCalls,
        { ...payload, status: "running", summary: toolActivityLabel(payload.tool, "running") },
      ],
    };
  }
  if (eventName === "tool_done" || eventName === "tool_error") {
    const status = eventName === "tool_done" ? "done" : "error";
    return {
      ...message,
      toolCalls: message.toolCalls.map((toolCall) =>
        toolCall.step === payload.step && toolCall.tool === payload.tool
          ? { ...toolCall, status, summary: toolActivityLabel(payload.tool, status, payload.message) }
          : toolCall,
      ),
    };
  }
  if (eventName === "citations") {
    return { ...message, citations: payload.cited_chunks || [] };
  }
  if (eventName === "done") {
    return { ...message, answer: payload.answer || message.answer || "No answer was returned." };
  }
  if (eventName === "error") {
    return { ...message, answer: `Error: ${payload.message || "The request failed."}` };
  }
  return message;
}

async function streamChat(question, authHeader, onEvent) {
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: authHeader },
    body: JSON.stringify({ question }),
  });
  if (response.status === 401) throw new SessionExpired();
  if (!response.ok) {
    const result = await response.json();
    throw new Error(result.detail || `Question failed (${response.status}).`);
  }
  if (!response.body) throw new Error("The server did not open a response stream.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  function emitBlock(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    try {
      onEvent(eventName, JSON.parse(dataLines.join("\n")));
    } catch {
      onEvent("error", { message: "Could not read a streamed server event." });
    }
  }

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    let boundary;
    while ((boundary = buffer.match(/\r?\n\r?\n/)) !== null) {
      emitBlock(buffer.slice(0, boundary.index));
      buffer = buffer.slice(boundary.index + boundary[0].length);
    }
    if (done) {
      if (buffer.trim()) emitBlock(buffer);
      break;
    }
  }
}

function AuthScreen({ authMode, setAuthMode, username, setUsername, password, setPassword, error, onSubmit }) {
  return (
    <form className="auth-form" onSubmit={onSubmit}>
      <h1>{authMode === "login" ? "Sign in" : "Create account"}</h1>
      <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Username" autoComplete="username" minLength={authMode === "register" ? 3 : 1} maxLength={80} required />
      <input value={password} onChange={(e) => setPassword(e.target.value)} placeholder={authMode === "register" ? "Password (12+ characters)" : "Password"}
        autoComplete={authMode === "register" ? "new-password" : "current-password"}
        minLength={authMode === "register" ? 12 : 1} maxLength={200} type="password" required />
      {error && <p role="alert">{error}</p>}
      <button className="send-button" type="submit">{authMode === "login" ? "Sign in" : "Register"}</button>
      <button type="button" onClick={() => setAuthMode(authMode === "login" ? "register" : "login")}>
        {authMode === "login" ? "Create an account" : "Already registered? Sign in"}
      </button>
    </form>
  );
}

function MessageItem({ message }) {
  return (
    <article className="exchange">
      <div className="user-row">
        <div className="user-bubble">{message.question}</div>
      </div>
      <div className="assistant-answer">
        <div className="answer-label">DocOps</div>
        {message.toolCalls.length > 0 && (
          <div className="tool-activity" aria-label="Tools called">
            <div className="tool-activity-heading">Tools called</div>
            {message.toolCalls.map((toolCall) => (
              <div className={`tool-call ${toolCall.status}`} key={`${toolCall.step}-${toolCall.tool}`}>
                <span className="tool-summary">{toolCall.summary}</span>
              </div>
            ))}
          </div>
        )}
        <div className="answer-text">{message.answer}</div>
        {message.citations.length > 0 && (
          <div className="citations">
            {message.citations.map((citation) => {
              const pages = (citation.page_numbers || []).join(", ") || "unknown";
              return (
                <details className="citation" key={citation.citation}>
                  <summary>
                    {citation.citation} · {citation.filename || "PDF"} · page
                    {pages.includes(",") ? "s" : ""} {pages}
                    {citation.chunk_index !== null && citation.chunk_index !== undefined &&
                      ` · chunk ${citation.chunk_index + 1}`}
                  </summary>
                  <p>{citation.text || ""}</p>
                </details>
              );
            })}
          </div>
        )}
      </div>
    </article>
  );
}

function App() {
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [messages, setMessages] = useState([]);
  const [authHeader, setAuthHeader] = useState(() => sessionStorage.getItem("docops_session") || "");
  const [authMode, setAuthMode] = useState("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const nextMessageId = useRef(0);
  const conversationRef = useRef(null);

  useEffect(() => {
    const conversation = conversationRef.current;
    if (!conversation) return;
    requestAnimationFrame(() => {
      conversation.scrollTop = conversation.scrollHeight;
    });
  }, [messages]);

  async function handleAuth(event) {
    event.preventDefault();
    setUploadStatus("");
    try {
      const trimmedUser = username.trim();
      const response = await fetch(`${API_BASE_URL}/auth/${authMode}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: trimmedUser, password }),
      });
      const result = await response.json();
      if (!response.ok) {
        setUploadStatus(readableApiError(result.detail));
        return;
      }
      if (!result.access_token) throw new Error("Missing session token.");
      const header = `Bearer ${result.access_token}`;
      sessionStorage.setItem("docops_session", header);
      setAuthHeader(header);
      setPassword("");
    } catch (error) {
      setUploadStatus(`Could not reach the server: ${error.message}`);
    }
  }

  function clearSession(message = "") {
    sessionStorage.removeItem("docops_session");
    setAuthHeader("");
    setAuthMode("login");
    setMessages([]);
    setQuestion("");
    setUsername("");
    setPassword("");
    setUploadStatus(message);
  }

  async function signOut() {
    clearSession();
    try {
      const response = await fetch(`${API_BASE_URL}/auth/logout`, {
        method: "POST",
        headers: { Authorization: authHeader },
      });
      if (!response.ok) throw new Error();
    } catch {
      setUploadStatus("Signed out locally. The server session may remain active until expiry.");
    }
  }

  async function handleFileSelect(event, fileType) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);
    setUploading(true);
    setUploadStatus(`Uploading ${file.name}…`);

    try {
      const endpoint = fileType === "csv" ? "/upload/csv" : "/upload/pdf";
      const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        method: "POST",
        headers: { Authorization: authHeader },
        body: formData,
      });
      if (response.status === 401) return clearSession("Session expired. Please sign in again.");
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || `Upload failed (${response.status}).`);
      const details = fileType === "csv" && result.columns?.length
        ? ` (${result.columns.length} columns, ${result.rows} rows)`
        : "";
      setUploadStatus(`${result.filename} is ready to ask about.${details}`);
    } catch (error) {
      setUploadStatus(`Upload failed: ${error.message}`);
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    const submittedQuestion = question.trim();
    if (!submittedQuestion || asking || uploading) return;

    const id = nextMessageId.current++;
    setMessages((current) => [
      ...current,
      { id, question: submittedQuestion, answer: "", citations: [], toolCalls: [] },
    ]);
    setQuestion("");
    setAsking(true);

    try {
      await streamChat(submittedQuestion, authHeader, (eventName, payload) => {
        setMessages((current) =>
          current.map((message) => (message.id === id ? applyStreamEvent(message, eventName, payload) : message)),
        );
      });
    } catch (error) {
      if (error instanceof SessionExpired) return clearSession("Session expired. Please sign in again.");
      setMessages((current) =>
        current.map((message) => (message.id === id ? { ...message, answer: `Error: ${error.message}` } : message)),
      );
    } finally {
      setAsking(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-mark" aria-hidden="true">D</div>
        <span>DocOps</span>
      </header>

      <main className="chat-page">
        {!authHeader ? (
          <AuthScreen
            authMode={authMode}
            setAuthMode={setAuthMode}
            username={username}
            setUsername={setUsername}
            password={password}
            setPassword={setPassword}
            error={uploadStatus}
            onSubmit={handleAuth}
          />
        ) : (
          <>
            <button type="button" onClick={signOut} disabled={uploading}>
              Sign out
            </button>
            <section
              ref={conversationRef}
              className={`conversation ${messages.length ? "has-messages" : ""}`}
              aria-live="polite"
            >
              {messages.length === 0 ? (
                <div className="empty-state">
                  <h1>What would you like to know?</h1>
                  <p>Upload a PDF, then ask a question about your documents.</p>
                </div>
              ) : (
                messages.map((message) => <MessageItem key={message.id} message={message} />)
              )}
            </section>

            <div className="composer-area">
              {uploadStatus && (
                <p className={`upload-status ${uploadStatus.startsWith("Upload failed") ? "error" : ""}`} role="status">
                  {uploading && <span className="spinner" aria-hidden="true" />}
                  {uploadStatus}
                </p>
              )}
              <form className="composer" onSubmit={handleAsk}>
                <label className={`upload-button ${uploading ? "disabled" : ""}`}>
                  <input type="file" accept="application/pdf,.pdf" onChange={(e) => handleFileSelect(e, "pdf")} disabled={uploading} aria-label="Upload a PDF" />
                  <span aria-hidden="true">＋</span>
                  <span className="upload-button-text">{uploading ? "Uploading" : "PDF"}</span>
                </label>
                <label className={`upload-button ${uploading ? "disabled" : ""}`}>
                  <input type="file" accept="text/csv,.csv" onChange={(e) => handleFileSelect(e, "csv")} disabled={uploading} aria-label="Upload a CSV" />
                  <span aria-hidden="true">＋</span>
                  <span className="upload-button-text">CSV</span>
                </label>
                <textarea
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      e.currentTarget.form.requestSubmit();
                    }
                  }}
                  placeholder="Ask anything about your PDFs"
                  aria-label="Your question"
                  rows={1}
                />
                <button className="send-button" type="submit" disabled={asking || uploading || !question.trim()} aria-label="Send question">
                  ↑
                </button>
              </form>
              <p className="composer-hint">Answers are based on your uploaded PDFs.</p>
            </div>
          </>
        )}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
