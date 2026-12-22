package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"time"
)

const (
	pageChars    = 18000 // ~5,500-6,000 tokens (fits 100% inside 8,192-cell Attention KV)
	overlapChars = 1500  // ~450 tokens overlap so functions/blocks aren't split mid-line
)

type ChatMessage struct {
	Role    string      `json:"role"`
	Content interface{} `json:"content"`
}

type ChatRequest struct {
	Model       string        `json:"model"`
	Messages    []ChatMessage `json:"messages"`
	MaxTokens   int           `json:"max_tokens,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
	Stream      bool          `json:"stream,omitempty"`
}

type ChatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

func extractText(content interface{}) string {
	switch v := content.(type) {
	case string:
		return v
	case []interface{}:
		var sb strings.Builder
		for _, item := range v {
			if m, ok := item.(map[string]interface{}); ok {
				if t, ok := m["text"].(string); ok {
					sb.WriteString(t)
				}
			}
		}
		return sb.String()
	}
	return ""
}

func splitPages(text string) []string {
	var pages []string
	n := len(text)
	for start := 0; start < n; start += (pageChars - overlapChars) {
		end := start + pageChars
		if end > n {
			end = n
		}
		pages = append(pages, text[start:end])
		if end == n {
			break
		}
	}
	return pages
}

func queryPage(backend string, model string, pageIdx, totalPages int, pageText, question string) string {
	temp := 0.0
	prompt := fmt.Sprintf(
		"You are scanning Page %d/%d of a large document.\n"+
			"Extract ONLY exact verbatim lines, functions, or facts that directly answer or relate to the Question below.\n"+
			"If this page contains nothing relevant to the Question, reply with exactly: NONE\n\n"+
			"=== PAGE %d/%d ===\n%s\n=== END PAGE ===\n\nQuestion: %s",
		pageIdx, totalPages, pageIdx, totalPages, pageText, question,
	)

	reqBody := ChatRequest{
		Model:       model,
		Messages:    []ChatMessage{{Role: "user", Content: prompt}},
		MaxTokens:   768,
		Temperature: &temp,
		Stream:      false,
	}
	raw, _ := json.Marshal(reqBody)

	client := &http.Client{Timeout: 10 * time.Minute}
	resp, err := client.Post(backend+"/v1/chat/completions", "application/json", bytes.NewReader(raw))
	if err != nil {
		log.Printf("[paged-proxy] page %d/%d error: %v", pageIdx, totalPages, err)
		return ""
	}
	defer resp.Body.Close()

	var parsed ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil || len(parsed.Choices) == 0 {
		return ""
	}
	ans := strings.TrimSpace(parsed.Choices[0].Message.Content)
	if strings.EqualFold(ans, "NONE") || strings.HasPrefix(strings.ToUpper(ans), "NONE\n") {
		return ""
	}
	return fmt.Sprintf("--- Relevant Extract from Page %d/%d ---\n%s", pageIdx, totalPages, ans)
}

func main() {
	listenAddr := flag.String("listen", ":8081", "Proxy listen address")
	backendURL := flag.String("backend", "http://127.0.0.1:8080", "Upstream llama-server URL")
	flag.Parse()

	target, err := url.Parse(*backendURL)
	if err != nil {
		log.Fatal(err)
	}
	reverseProxy := httputil.NewSingleHostReverseProxy(target)

	http.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		bodyBytes, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		r.Body.Close()

		var generic map[string]interface{}
		var parsed ChatRequest
		if err := json.Unmarshal(bodyBytes, &generic); err == nil && json.Unmarshal(bodyBytes, &parsed) == nil && len(parsed.Messages) > 0 {
			lastIdx := len(parsed.Messages) - 1
			lastText := extractText(parsed.Messages[lastIdx].Content)

			if len(lastText) > pageChars {
				// Separate large attached document from the trailing user question
				splitAt := strings.LastIndex(lastText, "\n\n")
				docText := lastText
				question := "Summarize and extract the key details from this document."
				if splitAt > pageChars/2 && len(lastText)-splitAt < 2000 {
					docText = lastText[:splitAt]
					question = strings.TrimSpace(lastText[splitAt:])
				}

				pages := splitPages(docText)
				log.Printf("[paged-proxy] Large input (%d chars) -> sweeping %d verbatim 6K-token pages (cached on disk by state_cache.json)...", len(docText), len(pages))

				var hits []string
				for i, p := range pages {
					log.Printf("[paged-proxy] Scanning page %d/%d...", i+1, len(pages))
					if hit := queryPage(*backendURL, parsed.Model, i+1, len(pages), p, question); hit != "" {
						hits = append(hits, hit)
					}
				}

				var merged string
				if len(hits) > 0 {
					merged = "Verbatim extracts found across the document:\n\n" + strings.Join(hits, "\n\n") + "\n\nUser Question: " + question
				} else {
					merged = "No exact matches were found across the document pages for: " + question
				}

				if msgs, ok := generic["messages"].([]interface{}); ok && len(msgs) > 0 {
					if lastMsg, ok := msgs[len(msgs)-1].(map[string]interface{}); ok {
						lastMsg["content"] = merged
					}
				}
				bodyBytes, _ = json.Marshal(generic)
			}
		}

		r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
		r.ContentLength = int64(len(bodyBytes))
		reverseProxy.ServeHTTP(w, r)
	})

	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		reverseProxy.ServeHTTP(w, r)
	})

	log.Printf("[paged-proxy] Listening on http://127.0.0.1%s -> forwarding to %s", *listenAddr, *backendURL)
	log.Fatal(http.ListenAndServe(*listenAddr, nil))
}
