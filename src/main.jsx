import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API_BASE_URL = "http://localhost:8000";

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
    list_csv_files: {
      running: "Checking for CSV files…",
      done: "CSV files checked",
      error: "Could not check CSV files",
    },
    query_csv: {
      running: "Searching CSV…",
      done: "CSV search complete",
      error: "CSV search failed",
    },
    summarize_csv: {
      running: "Analyzing CSV rows…",
      done: "CSV rows analyzed",
      error: "CSV analysis failed",
    },
  };
  const label = labels[tool]?.[state] || (state === "running" ? "Running tool…" : "Tool complete");
  return state === "error" && errorMessage ? `${label}: ${errorMessage}` : label;
}

function App() {
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [messages, setMessages] = useState([]);
  const [authToken, setAuthToken] = useState(() => localStorage.getItem("docops_token") || "");
  const [authMode, setAuthMode] = useState("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const nextMessageId = useRef(0);
  const conversationRef = useRef(null);

  async function handleAuth(event) {
    event.preventDefault();
    setUploadStatus("");
    try {
      const response = await fetch(`${API_BASE_URL}/auth/${authMode}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      const result = await response.json();
      if (!response.ok) {
        setUploadStatus(readableApiError(result.detail));
        return;
      }
      localStorage.setItem("docops_token", result.token);
      setAuthToken(result.token);
      setUploadStatus("");
    } catch (error) {
      setUploadStatus(`Could not reach the server: ${error.message}`);
    }
  }

  function authHeaders(headers = {}) {
    return { ...headers, Authorization: `Bearer ${authToken}` };
  }

  useEffect(() => {
    const conversation = conversationRef.current;
    if (!conversation) return;
    requestAnimationFrame(() => {
      conversation.scrollTop = conversation.scrollHeight;
    });
  }, [messages]);

  async function handleFileSelect(event, fileType) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);
    setUploading(true);
    setUploadStatus(`Uploading ${file.name}…`);

    try {
      const endpoint = fileType === "csv" ? "/upload/csv" : "/upload";
      const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        method: "POST",
        headers: authHeaders(),
        body: formData,
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.detail || `Upload failed (${response.status}).`);
      }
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
      const response = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ question: submittedQuestion, max_steps: 5 }),
      });
      if (!response.ok) {
        const result = await response.json();
        throw new Error(result.detail || `Question failed (${response.status}).`);
      }
      if (!response.body) throw new Error("The server did not open a response stream.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      function handleEvent(eventName, payload) {
        setMessages((current) =>
          current.map((message) => {
            if (message.id !== id) return message;

            if (eventName === "token") {
              return { ...message, answer: message.answer + (payload.text || "") };
            }
            if (eventName === "tool_call") {
              return {
                ...message,
                toolCalls: [
                  ...message.toolCalls,
                  {
                    ...payload,
                    status: "running",
                    summary: toolActivityLabel(payload.tool, "running"),
                  },
                ],
              };
            }
            if (eventName === "tool_done" || eventName === "tool_error") {
              return {
                ...message,
                toolCalls: message.toolCalls.map((toolCall) =>
                  toolCall.step === payload.step && toolCall.tool === payload.tool
                    ? {
                        ...toolCall,
                        status: eventName === "tool_done" ? "done" : "error",
                        summary:
                          eventName === "tool_done" && payload.tool === "list_csv_files"
                            ? payload.summary || toolActivityLabel(payload.tool, "done")
                            : toolActivityLabel(
                                payload.tool,
                                eventName === "tool_done" ? "done" : "error",
                                payload.message,
                              ),
                      }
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
          }),
        );
      }

      function parseBlock(block) {
        let eventName = "message";
        const dataLines = [];
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) return;
        try {
          handleEvent(eventName, JSON.parse(dataLines.join("\n")));
        } catch {
          handleEvent("error", { message: "Could not read a streamed server event." });
        }
      }

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        let boundary;
        while ((boundary = buffer.match(/\r?\n\r?\n/)) !== null) {
          const block = buffer.slice(0, boundary.index);
          buffer = buffer.slice(boundary.index + boundary[0].length);
          parseBlock(block);
        }
        if (done) {
          if (buffer.trim()) parseBlock(buffer);
          break;
        }
      }
    } catch (error) {
      setMessages((current) =>
        current.map((message) =>
          message.id === id ? { ...message, answer: `Error: ${error.message}` } : message,
        ),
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
        {!authToken ? (
          <form className="auth-form" onSubmit={handleAuth}>
            <h1>{authMode === "login" ? "Sign in" : "Create account"}</h1>
            <input value={username} onChange={(event) => setUsername(event.target.value)} placeholder="Username" minLength={3} required />
            <input value={password} onChange={(event) => setPassword(event.target.value)} placeholder="Password" type="password"required />
            {uploadStatus && <p role="alert">{uploadStatus}</p>}
            <button className="send-button" type="submit">{authMode === "login" ? "Sign in" : "Register"}</button>
            <button type="button" onClick={() => setAuthMode(authMode === "login" ? "register" : "login")}>{authMode === "login" ? "Create an account" : "Already registered? Sign in"}</button>
          </form>
        ) : <>
        <button type="button" onClick={() => { localStorage.removeItem("docops_token"); setAuthToken(""); setMessages([]); }}>Sign out</button>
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
            messages.map((message) => (
              <article className="exchange" key={message.id}>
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
            ))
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
              <input
                type="file"
                accept="application/pdf,.pdf"
                onChange={(event) => handleFileSelect(event, "pdf")}
                disabled={uploading}
                aria-label="Upload a PDF"
              />
              <span aria-hidden="true">＋</span>
              <span className="upload-button-text">{uploading ? "Uploading" : "PDF"}</span>
            </label>
            <label className={`upload-button ${uploading ? "disabled" : ""}`}>
              <input
                type="file"
                accept="text/csv,.csv"
                onChange={(event) => handleFileSelect(event, "csv")}
                disabled={uploading}
                aria-label="Upload a CSV"
              />
              <span aria-hidden="true">＋</span>
              <span className="upload-button-text">CSV</span>
            </label>
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form.requestSubmit();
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
        </>}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
