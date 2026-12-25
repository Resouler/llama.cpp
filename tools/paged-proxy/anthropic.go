package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

type anthropicRequest struct {
	Model       string        `json:"model"`
	System      interface{}   `json:"system,omitempty"`
	Messages    []interface{} `json:"messages"`
	MaxTokens   int           `json:"max_tokens,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
	Stream      bool          `json:"stream,omitempty"`
	Tools       []interface{} `json:"tools,omitempty"`
}

func extractAnthropicSystem(sys interface{}) string {
	switch v := sys.(type) {
	case string:
		return v
	case []interface{}:
		var parts []string
		for _, b := range v {
			if m, ok := b.(map[string]interface{}); ok {
				if t, _ := m["text"].(string); t != "" {
					parts = append(parts, t)
				}
			}
		}
		return strings.Join(parts, "\n\n")
	}
	return ""
}

func translateAnthropicToOpenAI(ar anthropicRequest) map[string]interface{} {
	var oaiMsgs []interface{}
	if sys := extractAnthropicSystem(ar.System); sys != "" {
		oaiMsgs = append(oaiMsgs, map[string]interface{}{"role": "system", "content": sys})
	}
	for _, raw := range ar.Messages {
		m, ok := raw.(map[string]interface{})
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		switch content := m["content"].(type) {
		case string:
			oaiMsgs = append(oaiMsgs, map[string]interface{}{"role": role, "content": content})
		case []interface{}:
			var texts []string
			var toolCalls []interface{}
			for _, blk := range content {
				bm, ok := blk.(map[string]interface{})
				if !ok {
					continue
				}
				bType, _ := bm["type"].(string)
				switch bType {
				case "text":
					if t, _ := bm["text"].(string); t != "" {
						texts = append(texts, t)
					}
				case "tool_use":
					id, _ := bm["id"].(string)
					name, _ := bm["name"].(string)
					argBytes, _ := json.Marshal(bm["input"])
					toolCalls = append(toolCalls, map[string]interface{}{
						"id":   id,
						"type": "function",
						"function": map[string]interface{}{
							"name":      name,
							"arguments": string(argBytes),
						},
					})
				case "tool_result":
					tcID, _ := bm["tool_use_id"].(string)
					resTxt := extractAnthropicSystem(bm["content"])
					oaiMsgs = append(oaiMsgs, map[string]interface{}{
						"role":         "tool",
						"tool_call_id": tcID,
						"content":      resTxt,
					})
				}
			}
			if len(texts) > 0 || len(toolCalls) > 0 {
				msg := map[string]interface{}{"role": role, "content": strings.Join(texts, "\n")}
				if len(toolCalls) > 0 {
					msg["tool_calls"] = toolCalls
				}
				oaiMsgs = append(oaiMsgs, msg)
			}
		}
	}

	var oaiTools []interface{}
	for _, t := range ar.Tools {
		tm, ok := t.(map[string]interface{})
		if !ok {
			continue
		}
		oaiTools = append(oaiTools, map[string]interface{}{
			"type": "function",
			"function": map[string]interface{}{
				"name":        tm["name"],
				"description": tm["description"],
				"parameters":  tm["input_schema"],
			},
		})
	}

	out := map[string]interface{}{
		"model":    ar.Model,
		"messages": oaiMsgs,
		"stream":   ar.Stream,
	}
	if ar.MaxTokens > 0 {
		out["max_tokens"] = ar.MaxTokens
	}
	if ar.Temperature != nil {
		out["temperature"] = *ar.Temperature
	}
	if len(oaiTools) > 0 {
		out["tools"] = oaiTools
	}
	return out
}

func (s *ProxyServer) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	var ar anthropicRequest
	if err := json.NewDecoder(r.Body).Decode(&ar); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	oaiPayload := translateAnthropicToOpenAI(ar)
	rawOAI, _ := json.Marshal(oaiPayload)

	// Route internally through /v1/chat/completions pipeline so all Part 1+2 rules apply.
	if !ar.Stream {
		req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(rawOAI))
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		rec := newMemoryResponseRecorder()
		s.handleChatCompletions(rec, req)
		if rec.code >= 400 {
			http.Error(w, rec.body.String(), rec.code)
			return
		}
		var cr ChatResponse
		if err := json.Unmarshal(rec.body.Bytes(), &cr); err != nil || len(cr.Choices) == 0 {
			http.Error(w, "invalid backend chat response", http.StatusBadGateway)
			return
		}
		var blocks []interface{}
		if txt := cr.Choices[0].Message.Content; txt != "" {
			blocks = append(blocks, map[string]interface{}{"type": "text", "text": txt})
		}
		stopReason := "end_turn"
		for _, tc := range cr.Choices[0].Message.ToolCalls {
			stopReason = "tool_use"
			tcm, _ := tc.(map[string]interface{})
			fn, _ := tcm["function"].(map[string]interface{})
			var inputObj interface{}
			_ = json.Unmarshal([]byte(fmt.Sprint(fn["arguments"])), &inputObj)
			if inputObj == nil {
				inputObj = map[string]interface{}{}
			}
			blocks = append(blocks, map[string]interface{}{
				"type":  "tool_use",
				"id":    tcm["id"],
				"name":  fn["name"],
				"input": inputObj,
			})
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"id":          fmt.Sprintf("msg_%d", time.Now().UnixNano()),
			"type":        "message",
			"role":        "assistant",
			"model":       ar.Model,
			"content":     blocks,
			"stop_reason": stopReason,
			"usage":       map[string]int{"input_tokens": 1, "output_tokens": 1},
		})
		return
	}

	// Streaming Anthropic SSE adapter via loopback pipe.
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	flusher, _ := w.(http.Flusher)

	pr, pw := io.Pipe()
	req, _ := http.NewRequestWithContext(r.Context(), http.MethodPost, "/v1/chat/completions", bytes.NewReader(rawOAI))
	go func() {
		sw := &streamPipeWriter{header: make(http.Header), pw: pw}
		s.handleChatCompletions(sw, req)
		_ = pw.Close()
	}()

	emitAnthropicEvent(w, flusher, "message_start", map[string]interface{}{
		"type":    "message_start",
		"message": map[string]interface{}{"id": fmt.Sprintf("msg_%d", time.Now().UnixNano()), "type": "message", "role": "assistant", "model": ar.Model, "content": []interface{}{}},
	})
	emitAnthropicEvent(w, flusher, "content_block_start", map[string]interface{}{
		"type": "content_block_start", "index": 0, "content_block": map[string]string{"type": "text", "text": ""},
	})

	sc := bufio.NewScanner(pr)
	for sc.Scan() {
		ln := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(ln, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(ln, "data: ")
		if payload == "[DONE]" {
			break
		}
		deltaTxt, _ := extractSSEDelta(payload)
		if deltaTxt != "" {
			emitAnthropicEvent(w, flusher, "content_block_delta", map[string]interface{}{
				"type": "content_block_delta", "index": 0, "delta": map[string]string{"type": "text_delta", "text": deltaTxt},
			})
		}
	}
	emitAnthropicEvent(w, flusher, "content_block_stop", map[string]interface{}{"type": "content_block_stop", "index": 0})
	emitAnthropicEvent(w, flusher, "message_delta", map[string]interface{}{"type": "message_delta", "delta": map[string]string{"stop_reason": "end_turn"}})
	emitAnthropicEvent(w, flusher, "message_stop", map[string]interface{}{"type": "message_stop"})
}

func emitAnthropicEvent(w io.Writer, flusher http.Flusher, ev string, data interface{}) {
	raw, _ := json.Marshal(data)
	_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev, string(raw))
	if flusher != nil {
		flusher.Flush()
	}
}

type memoryResponseRecorder struct {
	header http.Header
	body   bytes.Buffer
	code   int
}

func newMemoryResponseRecorder() *memoryResponseRecorder {
	return &memoryResponseRecorder{header: make(http.Header), code: http.StatusOK}
}

func (m *memoryResponseRecorder) Header() http.Header         { return m.header }
func (m *memoryResponseRecorder) Write(p []byte) (int, error) { return m.body.Write(p) }
func (m *memoryResponseRecorder) WriteHeader(c int)           { m.code = c }

type streamPipeWriter struct {
	header http.Header
	pw     *io.PipeWriter
}

func (s *streamPipeWriter) Header() http.Header         { return s.header }
func (s *streamPipeWriter) Write(p []byte) (int, error) { return s.pw.Write(p) }
func (s *streamPipeWriter) WriteHeader(int)             {}
func (s *streamPipeWriter) Flush()                      {}