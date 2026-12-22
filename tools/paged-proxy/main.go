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
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"
)

type ProxyConfig struct {
	Listen            string  `json:"listen"`
	Backend           string  `json:"backend"`
	PageChars         int     `json:"page_chars"`
	OverlapChars      int     `json:"overlap_chars"`
	MaxHitPages       int     `json:"max_hit_pages"`
	MaxTokens         int     `json:"max_tokens"` // -1 = unlimited
	Temperature       float64 `json:"temperature"`
	TimeoutSeconds    int     `json:"timeout_seconds"`
	PagePromptPrefix  string  `json:"page_prompt_prefix"`
	MergePromptPrefix string  `json:"merge_prompt_prefix"`
}

func defaultConfig() ProxyConfig {
	return ProxyConfig{
		Listen:         ":8081",
		Backend:        "http://127.0.0.1:1234",
		PageChars:      18000,
		OverlapChars:   1500,
		MaxHitPages:    4,
		MaxTokens:      -1,
		Temperature:    0.0,
		TimeoutSeconds: 600,
		PagePromptPrefix: "Keep thinking brief. Output ONLY exact verbatim lines, functions, or facts from this page that answer the Question below.\n" +
			"If this page contains nothing relevant to the Question, reply with exactly: NONE",
		MergePromptPrefix: "Verbatim extracts found across the document (reproduce exact code/text faithfully without omitting lines):",
	}
}

func getConfigPath() string {
	exe, err := os.Executable()
	if err == nil {
		return filepath.Join(filepath.Dir(exe), "paged_proxy.json")
	}
	return "paged_proxy.json"
}

func loadConfig() ProxyConfig {
	cfg := defaultConfig()
	cfgPath := getConfigPath()

	data, err := os.ReadFile(cfgPath)
	if err != nil {
		if os.IsNotExist(err) {
			if raw, mErr := json.MarshalIndent(cfg, "", "  "); mErr == nil {
				_ = os.WriteFile(cfgPath, raw, 0644)
				log.Printf("[paged-proxy] Created default config at %s", cfgPath)
			}
		}
		return cfg
	}

	_ = json.Unmarshal(data, &cfg)
	if cfg.Listen == "" {
		cfg.Listen = ":8081"
	}
	if cfg.Backend == "" {
		cfg.Backend = "http://127.0.0.1:1234"
	}
	if cfg.PageChars <= 0 {
		cfg.PageChars = 18000
	}
	if cfg.OverlapChars < 0 || cfg.OverlapChars >= cfg.PageChars {
		cfg.OverlapChars = 1500
	}
	if cfg.MaxHitPages < 0 {
		cfg.MaxHitPages = 4
	}
	if cfg.MaxTokens == 0 {
		cfg.MaxTokens = -1
	}
	if cfg.TimeoutSeconds <= 0 {
		cfg.TimeoutSeconds = 600
	}
	if strings.TrimSpace(cfg.PagePromptPrefix) == "" {
		cfg.PagePromptPrefix = defaultConfig().PagePromptPrefix
	}
	if strings.TrimSpace(cfg.MergePromptPrefix) == "" {
		cfg.MergePromptPrefix = defaultConfig().MergePromptPrefix
	}
	return cfg
}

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

func splitPages(text string, pageChars, overlapChars int) []string {
	var pages []string
	n := len(text)
	step := pageChars - overlapChars
	if step <= 0 {
		step = pageChars
	}
	for start := 0; start < n; start += step {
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

func selectRelevantPages(pages []string, question string, maxHitPages int) []int {
	if maxHitPages == 0 {
		all := make([]int, len(pages))
		for i := range pages {
			all[i] = i
		}
		return all
	}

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

func queryPage(cfg ProxyConfig, model string, pageIdx, totalPages int, pageText, question string) string {
	temp := cfg.Temperature
	prompt := fmt.Sprintf(
		"You are scanning Page %d/%d of a large document.\n%s\n\n"+
			"=== PAGE %d/%d ===\n%s\n=== END PAGE ===\n\nQuestion: %s",
		pageIdx, totalPages, cfg.PagePromptPrefix, pageIdx, totalPages, pageText, question,
	)

	reqBody := ChatRequest{
		Model:       model,
		Messages:    []ChatMessage{{Role: "user", Content: prompt}},
		MaxTokens:   cfg.MaxTokens,
		Temperature: &temp,
		Stream:      false,
	}
	raw, _ := json.Marshal(reqBody)

	client := &http.Client{Timeout: time.Duration(cfg.TimeoutSeconds) * time.Second}
	resp, err := client.Post(cfg.Backend+"/v1/chat/completions", "application/json", bytes.NewReader(raw))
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
	bootCfg := loadConfig()
	listenFlag := flag.String("listen", "", "Override listen address from paged_proxy.json")
	backendFlag := flag.String("backend", "", "Override backend URL from paged_proxy.json")
	flag.Parse()

	listenAddr := bootCfg.Listen
	if *listenFlag != "" {
		listenAddr = *listenFlag
	}

	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		cfg := loadConfig() // Hot-reload on every request
		if *backendFlag != "" {
			cfg.Backend = *backendFlag
		}

		target, err := url.Parse(cfg.Backend)
		if err != nil {
			http.Error(w, "Invalid backend URL in paged_proxy.json", http.StatusInternalServerError)
			return
		}

		if r.URL.Path == "/v1/chat/completions" && r.Method == http.MethodPost {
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

				if len(lastText) > cfg.PageChars {
					splitAt := strings.LastIndex(lastText, "\n\n")
					docText := lastText
					question := "Summarize and extract the key details from this document."
					if splitAt > cfg.PageChars/2 && len(lastText)-splitAt < 2000 {
						docText = lastText[:splitAt]
						question = strings.TrimSpace(lastText[splitAt:])
					}

					pages := splitPages(docText, cfg.PageChars, cfg.OverlapChars)
					targetIndices := selectRelevantPages(pages, question, cfg.MaxHitPages)
					log.Printf("[paged-proxy] Large input (%d chars, %d pages) -> inspecting %d candidate page(s)...", len(docText), len(pages), len(targetIndices))

					var hits []string
					for _, idx := range targetIndices {
						log.Printf("[paged-proxy] Scanning page %d/%d...", idx+1, len(pages))
						if hit := queryPage(cfg, parsed.Model, idx+1, len(pages), pages[idx], question); hit != "" {
							hits = append(hits, hit)
						}
					}

					var merged string
					if len(hits) > 0 {
						merged = cfg.MergePromptPrefix + "\n\n" + strings.Join(hits, "\n\n") + "\n\nUser Question: " + question
					} else {
						merged = "No exact matches were found across the document pages for: " + question
					}

					if msgs, ok := generic["messages"].([]interface{}); ok && len(msgs) > 0 {
						if lastMsg, ok := msgs[len(msgs)-1].(map[string]interface{}); ok {
							lastMsg["content"] = merged
						}
					}
				}

				if _, hasMax := generic["max_tokens"]; !hasMax {
					generic["max_tokens"] = cfg.MaxTokens
				}
				bodyBytes, _ = json.Marshal(generic)
			}

			r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
			r.ContentLength = int64(len(bodyBytes))
		}

		httputil.NewSingleHostReverseProxy(target).ServeHTTP(w, r)
	})

	log.Printf("[paged-proxy] Listening on http://127.0.0.1%s -> forwarding to %s (config: %s)", listenAddr, bootCfg.Backend, getConfigPath())
	log.Fatal(http.ListenAndServe(listenAddr, nil))
}

