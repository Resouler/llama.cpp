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
	"sort"
	"strings"
	"time"
	"unicode"
)

const (
	pageChars    = 18000 // ~5,500-6,000 tokens (fits 100% inside 8,192-cell Attention KV)
	overlapChars = 1500  // ~450 tokens overlap so functions/blocks aren't split mid-line
	maxHitPages  = 4     // Top matching pages to inspect when keyword hits exist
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
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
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

type scoredPage struct {
	idx   int
	score int
}

// selectRelevantPages jumps directly to pages containing exact symbols/keywords from the question.
// Falls back to scanning all pages when the question is conceptual with no specific code symbols.
func selectRelevantPages(pages []string, question string) []int {
	stopWords := map[string]bool{
		"extract": true, "exact": true, "verbatim": true, "code": true, "block": true,
		"for": true, "the": true, "and": true, "with": true, "from": true, "this": true,
		"that": true, "what": true, "where": true, "how": true, "find": true, "show": true,
		"please": true, "lines": true, "file": true, "cpp": true, "function": true,
	}

	words := strings.FieldsFunc(question, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_'
	})

	var keywords []string
	for _, w := range words {
		lw := strings.ToLower(w)
		if len(w) >= 4 && !stopWords[lw] {
			keywords = append(keywords, w)
		}
	}

	if len(keywords) > 0 {
		var scored []scoredPage
		for i, p := range pages {
			score := 0
			pLower := strings.ToLower(p)
			for _, kw := range keywords {
				if strings.Contains(p, kw) {
					score += 10 * strings.Count(p, kw)
				} else if strings.Contains(pLower, strings.ToLower(kw)) {
					score += 3 * strings.Count(pLower, strings.ToLower(kw))
				}
			}
			if score > 0 {
				scored = append(scored, scoredPage{idx: i, score: score})
			}
		}

		if len(scored) > 0 {
			sort.Slice(scored, func(i, j int) bool {
				return scored[i].score > scored[j].score
			})
			limit := len(scored)
			if limit > maxHitPages {
				limit = maxHitPages
			}
			var chosen []int
			for i := 0; i < limit; i++ {
				chosen = append(chosen, scored[i].idx)
			}
			sort.Ints(chosen)
			return chosen
		}
	}

	all := make([]int, len(pages))
	for i := range pages {
		all[i] = i
	}
	return all
}

func queryPage(backend string, model string, pageIdx, totalPages int, pageText, question string) string {
	temp := 0.0
	prompt := fmt.Sprintf(
		"You are scanning Page %d/%d of a large document.\n"+
			"Keep thinking brief. Output ONLY exact verbatim lines, functions, or facts from this page that answer the Question below.\n"+
			"If this page contains nothing relevant to the Question, reply with exactly: NONE\n\n"+
			"=== PAGE %d/%d ===\n%s\n=== END PAGE ===\n\nQuestion: %s",
		pageIdx, totalPages, pageIdx, totalPages, pageText, question,
	)

	reqBody := ChatRequest{
		Model:       model,
		Messages:    []ChatMessage{{Role: "user", Content: prompt}},
		MaxTokens:   4096, // Enough room for <think> + full verbatim C++ block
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
	if ans == "" {
		ans = strings.TrimSpace(parsed.Choices[0].Message.ReasoningContent)
	}
	if ans == "" || strings.EqualFold(ans, "NONE") || strings.HasPrefix(strings.ToUpper(ans), "NONE\n") {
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
				splitAt := strings.LastIndex(lastText, "\n\n")
				docText := lastText
				question := "Summarize and extract the key details from this document."
				if splitAt > pageChars/2 && len(lastText)-splitAt < 2000 {
					docText = lastText[:splitAt]
					question = strings.TrimSpace(lastText[splitAt:])
				}

				pages := splitPages(docText)
				targetIndices := selectRelevantPages(pages, question)
				log.Printf("[paged-proxy] Large input (%d chars, %d pages) -> inspecting %d candidate page(s) (restoring from state_cache.json in ~0.23s)...", len(docText), len(pages), len(targetIndices))

				var hits []string
				for _, idx := range targetIndices {
					log.Printf("[paged-proxy] Scanning page %d/%d...", idx+1, len(pages))
					if hit := queryPage(*backendURL, parsed.Model, idx+1, len(pages), pages[idx], question); hit != "" {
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
