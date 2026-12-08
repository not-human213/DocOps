import React, { useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API_BASE_URL = "http://localhost:8000";

function App() {
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [messages, setMessages] = useState([]);
  const nextMessageId = useRef(0);

  async function handleFileSelect(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);
    setUploading(true);
    setUploadStatus(`Uploading ${file.name}…`);

    try {
      const response = await fetch(`${API_BASE_URL}/upload`, {
        method: "POST",
        body: formData,
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.detail || `Upload failed (${response.status}).`);
      }
      setUploadStatus(`${result.filename} is ready to ask about.`);
    } catch (error) {
      setUploadStatus(`Upload failed: ${error.message}`);
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    const submittedQuestion = question.trim();
    if (!submittedQuestion || asking) return;

    const id = nextMessageId.current++;
    setMessages((current) => [
      ...current,
      { id, question: submittedQuestion, answer: "Thinking…", citations: [] },
    ]);
    setQuestion("");
    setAsking(true);

    try {
      const response = await fetch(`${API_BASE_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: submittedQuestion }),
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.detail || `Question failed (${response.status}).`);
      }
      setMessages((current) =>
        current.map((message) =>
          message.id === id
            ? { ...message, answer: result.answer, citations: result.cited_chunks || [] }
            : message,
        ),
      );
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
        <section className={`conversation ${messages.length ? "has-messages" : ""}`} aria-live="polite">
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
                onChange={handleFileSelect}
                disabled={uploading}
                aria-label="Upload a PDF"
              />
              <span aria-hidden="true">＋</span>
              <span className="upload-button-text">{uploading ? "Uploading" : "PDF"}</span>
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
            <button className="send-button" type="submit" disabled={asking || !question.trim()} aria-label="Send question">
              ↑
            </button>
          </form>
          <p className="composer-hint">Answers are based on your uploaded PDFs.</p>
        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
