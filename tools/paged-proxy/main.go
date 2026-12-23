package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

type ProxyConfig struct {
	Listen            string  `json:"listen"`
	Backend           string  `json:"backend"`
	PageChars         int     `json:"page_chars"`
	OverlapChars      int     `json:"overlap_chars"`
	MaxHitPages       int     `json:"max_hit_pages"`
	MaxPinnedChars    int     `json:"max_pinned_chars"`
	MaxMergeChars     int     `json:"max_merge_chars"`
	PageMaxTokens     int     `json:"page_max_tokens"`
	MaxTokens         int     `json:"max_tokens"` // -1 = unlimited for Stage 2 final synthesis
	DisablePageThink  bool    `json:"disable_page_thinking"`
	Temperature       float64 `json:"temperature"`
	TimeoutSeconds    int     `json:"timeout_seconds"`
	PagePromptPrefix  string  `json:"page_prompt_prefix"`
	MergePromptPrefix string  `json:"merge_prompt_prefix"`
}

func defaultConfig() ProxyConfig {
	return ProxyConfig{
		Listen:           ":8081",
		Backend:          "http://127.0.0.1:1234",
		PageChars:        18000,
		OverlapChars:     1500,
		MaxHitPages:      4,
		MaxPinnedChars:   3000,
		MaxMergeChars:    16500,
		PageMaxTokens:    1536,
		MaxTokens:        -1,
		DisablePageThink: true,
		Temperature:      0.0,
		TimeoutSeconds:   600,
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

	if uErr := json.Unmarshal(data, &cfg); uErr != nil {
		log.Printf("[paged-proxy] Warning: failed to parse %s (%v); using defaults", cfgPath, uErr)
		return defaultConfig()
	}

	if cfg.Listen == "" {
		cfg.Listen = ":8081"
	}
	if cfg.Backend == "" {
		cfg.Backend = "http://127.0.0.1:1234"
	}
	if cfg.PageChars <= 0 {
		cfg.PageChars = 18000
	}
	if cfg.OverlapChars < 0 {
		cfg.OverlapChars = 0
	}
	if cfg.OverlapChars >= cfg.PageChars {
		cfg.OverlapChars = cfg.PageChars / 10
	}
	if cfg.MaxHitPages < 0 {
		cfg.MaxHitPages = 4
	}
	if cfg.MaxPinnedChars <= 0 {
		cfg.MaxPinnedChars = 3000
	}
	if cfg.MaxMergeChars <= 0 {
		cfg.MaxMergeChars = 16500
	}
	if cfg.PageMaxTokens == 0 {
		cfg.PageMaxTokens = 1536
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
	Model              string                 `json:"model"`
	Messages           []ChatMessage          `json:"messages"`
	MaxTokens          int                    `json:"max_tokens,omitempty"`
	Temperature        *float64               `json:"temperature,omitempty"`
	Stream             bool                   `json:"stream,omitempty"`
	ChatTemplateKwargs map[string]interface{} `json:"chat_template_kwargs,omitempty"`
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
		var parts []string
		for _, item := range v {
			if m, ok := item.(map[string]interface{}); ok {
				if t, ok := m["text"].(string); ok && strings.TrimSpace(t) != "" {
					parts = append(parts, t)
				}
			}
		}
		return strings.Join(parts, "\n\n")
	}
	return ""
}

func separateDocAndQuestion(raw string, pageChars int) (string, string) {
	norm := strings.TrimSpace(strings.ReplaceAll(raw, "\(\r\\)n", "\n"))
	if norm == "" {
		return "", "Summarize and extract the key details from this document."
	}

	if fenceAt := strings.LastIndex(norm, "\n```"); fenceAt > len(norm)/2 {
		afterFence := strings.TrimSpace(norm[fenceAt+4:])
		if len(afterFence) > 0 && len(afterFence) < 2000 {
			return strings.TrimSpace(norm[:fenceAt+4]), afterFence
		}
	}

	firstBreak := strings.Index(norm, "\n\n")
	lastBreak := strings.LastIndex(norm, "\n\n")
	if firstBreak > 0 && firstBreak < 1000 && lastBreak > firstBreak {
		head := strings.TrimSpace(norm[:firstBreak])
		tail := strings.TrimSpace(norm[lastBreak+2:])
		if len(head) > 0 && (strings.HasSuffix(tail, "}") || strings.HasSuffix(tail, ";") || strings.HasSuffix(tail, "*/")) {
			return strings.TrimSpace(norm[firstBreak+2:]), head
		}
	}

	if lastBreak > pageChars/2 && len(norm)-lastBreak < 2000 {
		tail := strings.TrimSpace(norm[lastBreak+2:])
		if len(tail) > 0 {
			return strings.TrimSpace(norm[:lastBreak]), tail
		}
	}

	return norm, "Summarize and extract the key details from this document."
}

func splitPages(text string, pageChars, overlapChars int) []string {
	var pages []string
	n := len(text)
	if n == 0 || pageChars <= 0 {
		return pages
	}
	if overlapChars < 0 {
		overlapChars = 0
	}
	if overlapChars >= pageChars {
		overlapChars = pageChars / 10
	}

	for start := 0; start < n; {
		end := start + pageChars
		if end >= n {
			pages = append(pages, text[start:n])
			break
		}

		snapFloor := end - 2000
		if minSpan := start + (pageChars*3)/4; snapFloor < minSpan {
			snapFloor = minSpan
		}
		if nl := strings.LastIndexByte(text[snapFloor:end], '\n'); nl >= 0 {
			end = snapFloor + nl + 1
		} else {
			for end > start+4 && !utf8.RuneStart(text[end]) {
				end--
			}
		}

		pages = append(pages, text[start:end])

		nextStart := end - overlapChars
		if nextStart <= start {
			nextStart = end
		} else {
			if nl := strings.IndexByte(text[nextStart:end], '\n'); nl >= 0 && nextStart+nl+1 < end {
				nextStart += nl + 1
			} else {
				for nextStart < end && !utf8.RuneStart(text[nextStart]) {
					nextStart++
				}
			}
		}
		start = nextStart
	}
	return pages
}
func extractPinnedSystem(msgs []ChatMessage, maxPinnedChars int) string {
	if maxPinnedChars <= 0 {
		maxPinnedChars = 3000
	}
	var sysParts []string
	for _, m := range msgs {
		if strings.EqualFold(m.Role, "system") {
			if t := strings.TrimSpace(extractText(m.Content)); t != "" {
				sysParts = append(sysParts, t)
			}
		}
	}
	joined := strings.Join(sysParts, "\n\n")
	if len(joined) <= maxPinnedChars {
		return joined
	}
	cut := maxPinnedChars
	if nl := strings.LastIndexByte(joined[:cut], '\n'); nl > maxPinnedChars/2 {
		cut = nl
	} else {
		for cut > 0 && !utf8.RuneStart(joined[cut]) {
			cut--
		}
	}
	return strings.TrimSpace(joined[:cut])
}

func effectivePageBudget(basePageChars, pinnedChars int) int {
	if pinnedChars <= 0 {
		return basePageChars
	}
	shrunk := basePageChars - int(math.Ceil(1.25*float64(pinnedChars)))
	floor := 8000
	if basePageChars < floor {
		floor = basePageChars / 2
	}
	if shrunk < floor {
		return floor
	}
	return shrunk
}

func selectRelevantPages(pages []string, question string, maxHitPages int) []int {
	if len(pages) == 0 {
		return nil
	}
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
		"return": true, "struct": true, "class": true, "const": true, "void": true,
		"string": true, "value": true, "error": true, "check": true, "change": true,
		"update": true, "explain": true, "describe": true, "using": true, "which": true,
		"into": true, "about": true, "between": true, "does": true, "have": true,
		"will": true, "should": true, "could": true, "would": true, "make": true,
		"only": true, "need": true, "there": true, "their": true, "these": true,
	}

	words := strings.FieldsFunc(question, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_'
	})

	seen := make(map[string]bool)
	var keywords []string
	for _, w := range words {
		lw := strings.ToLower(w)
		if stopWords[lw] || seen[lw] {
			continue
		}
		isAcronymOrSymbol := len(w) >= 2 && (w == strings.ToUpper(w) || strings.ContainsRune(w, '_'))
		if len(w) >= 4 || isAcronymOrSymbol {
			seen[lw] = true
			keywords = append(keywords, w)
		}
	}

	if len(keywords) > 0 {
		pagesLower := make([]string, len(pages))
		df := make([]int, len(keywords))
		for i, p := range pages {
			pagesLower[i] = strings.ToLower(p)
		}
		for k, kw := range keywords {
			lkw := strings.ToLower(kw)
			for i := range pages {
				if strings.Contains(pagesLower[i], lkw) {
					df[k]++
				}
			}
		}

		type scoredFloat struct {
			idx   int
			score float64
		}
		var scored []scoredFloat
		nPages := float64(len(pages))
		for i, p := range pages {
			score := 0.0
			distinct := 0
			pLow := pagesLower[i]
			for k, kw := range keywords {
				if df[k] == 0 {
					continue
				}
				idf := math.Log(1.0 + nPages/float64(1+df[k]))
				lkw := strings.ToLower(kw)
				cntExact := strings.Count(p, kw)
				cntLow := strings.Count(pLow, lkw)
				if cntLow == 0 {
					continue
				}
				distinct++
				if cntExact > 0 {
					score += (1.0 + math.Log(float64(cntExact))) * 2.0 * idf
				} else {
					score += (1.0 + math.Log(float64(cntLow))) * 0.8 * idf
				}
			}
			if distinct > 0 {
				score += 2.5 * float64(distinct)
				scored = append(scored, scoredFloat{idx: i, score: score})
			}
		}

		if len(scored) > 0 {
			sort.SliceStable(scored, func(i, j int) bool {
				return scored[i].score > scored[j].score
			})
			limit := len(scored)
			if limit > maxHitPages {
				limit = maxHitPages
			}
			chosen := make([]int, limit)
			for i := 0; i < limit; i++ {
				chosen[i] = scored[i].idx
			}
			sort.Ints(chosen)
			return chosen
		}
	}

	if len(pages) <= maxHitPages {
		all := make([]int, len(pages))
		for i := range pages {
			all[i] = i
		}
		return all
	}
	chosen := make([]int, 0, maxHitPages)
	for i := 0; i < maxHitPages; i++ {
		idx := (i * (len(pages) - 1)) / (maxHitPages - 1)
		if len(chosen) == 0 || chosen[len(chosen)-1] != idx {
			chosen = append(chosen, idx)
		}
	}
	return chosen
}
func buildCacheStablePagePrompt(prefix, pinnedSys, pageText, question string, pageIdx, totalPages int) string {
	sum := sha256.Sum256([]byte(pageText))
	pageTag := hex.EncodeToString(sum[:4])
	var sb strings.Builder
	if pinnedSys != "" {
		sb.WriteString("=== PINNED CONTEXT ===\n")
		sb.WriteString(pinnedSys)
		sb.WriteString("\n=== END PINNED CONTEXT ===\n\n")
	}
	sb.WriteString("You are scanning a document page.\n")
	sb.WriteString(prefix)
	sb.WriteString(fmt.Sprintf("\n\n=== PAGE [%s] ===\n%s\n=== END PAGE ===\n\n", pageTag, pageText))
	sb.WriteString(fmt.Sprintf("Location: Page %d/%d\nQuestion: %s", pageIdx, totalPages, question))
	return sb.String()
}

func cleanPageAnswer(content, reasoning string) (string, bool) {
	ans := strings.TrimSpace(content)
	for {
		start := strings.Index(ans, "<think>")
		end := strings.Index(ans, "</think>")
		if start >= 0 && end > start {
			ans = strings.TrimSpace(ans[:start] + ans[end+len("</think>"):])
			continue
		}
		break
	}
	if ans == "" {
		if strings.TrimSpace(reasoning) != "" {
			log.Printf("[paged-proxy] page returned empty content with reasoning only; skipping")
		}
		return "", false
	}
	upper := strings.ToUpper(ans)
	if upper == "NONE" || strings.HasPrefix(upper, "NONE\n") || strings.HasPrefix(upper, "NONE.") {
		return "", false
	}
	return ans, true
}

func collectUserDocsAndScrub(msgs []interface{}, parsed []ChatMessage, pageChars int) ([]string, int) {
	lastIdx := len(parsed) - 1
	var docs []string
	for i := 0; i < lastIdx; i++ {
		if !strings.EqualFold(parsed[i].Role, "user") {
			continue
		}
		msgText := extractText(parsed[i].Content)
		if len(msgText) > pageChars {
			docText, priorQ := separateDocAndQuestion(msgText, pageChars)
			docs = append(docs, docText)
			if m, ok := msgs[i].(map[string]interface{}); ok {
				m["content"] = fmt.Sprintf("[Large document (%d chars) attached earlier for query: %s]", len(docText), priorQ)
			}
		}
	}
	return docs, lastIdx
}

func queryPage(cfg ProxyConfig, model string, pinnedSys string, pageIdx, totalPages int, pageText, question string) string {
	temp := cfg.Temperature
	prompt := buildCacheStablePagePrompt(cfg.PagePromptPrefix, pinnedSys, pageText, question, pageIdx, totalPages)

	reqBody := ChatRequest{
		Model:       model,
		Messages:    []ChatMessage{{Role: "user", Content: prompt}},
		MaxTokens:   cfg.PageMaxTokens,
		Temperature: &temp,
		Stream:      false,
	}
	if cfg.DisablePageThink {
		reqBody.ChatTemplateKwargs = map[string]interface{}{"enable_thinking": false}
	}
	raw, _ := json.Marshal(reqBody)

	client := &http.Client{Timeout: time.Duration(cfg.TimeoutSeconds) * time.Second}
	resp, err := client.Post(cfg.Backend+"/v1/chat/completions", "application/json", bytes.NewReader(raw))
	if err != nil {
		log.Printf("[paged-proxy] page %d/%d error: %v", pageIdx, totalPages, err)
		return ""
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		log.Printf("[paged-proxy] page %d/%d HTTP %d: %s", pageIdx, totalPages, resp.StatusCode, strings.TrimSpace(string(errBody)))
		return ""
	}

	var parsed ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil || len(parsed.Choices) == 0 {
		return ""
	}
	ans, ok := cleanPageAnswer(parsed.Choices[0].Message.Content, parsed.Choices[0].Message.ReasoningContent)
	if !ok {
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
		cfg := loadConfig()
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
				pinnedSys := extractPinnedSystem(parsed.Messages, cfg.MaxPinnedChars)
				effPageChars := effectivePageBudget(cfg.PageChars, len(pinnedSys))

				if msgs, ok := generic["messages"].([]interface{}); ok {
					attachedDocs, lastIdx := collectUserDocsAndScrub(msgs, parsed.Messages, effPageChars)
					lastText := extractText(parsed.Messages[lastIdx].Content)
					hasCurrentDoc := len(lastText) > effPageChars
					question := strings.TrimSpace(lastText)

					if hasCurrentDoc {
						docText, parsedQ := separateDocAndQuestion(lastText, effPageChars)
						attachedDocs = append(attachedDocs, docText)
						question = parsedQ
					}

					if len(attachedDocs) > 0 && question != "" {
						var allPages []string
						for _, doc := range attachedDocs {
							allPages = append(allPages, splitPages(doc, effPageChars, cfg.OverlapChars)...)
						}

						targetIndices := selectRelevantPages(allPages, question, cfg.MaxHitPages)
						log.Printf("[paged-proxy] Sweeping %d candidate page(s) out of %d total (eff_page_chars=%d)...", len(targetIndices), len(allPages), effPageChars)

						var hits []string
						totalMergeLen := 0
						for _, idx := range targetIndices {
							log.Printf("[paged-proxy] Scanning page %d/%d...", idx+1, len(allPages))
							if hit := queryPage(cfg, parsed.Model, pinnedSys, idx+1, len(allPages), allPages[idx], question); hit != "" {
								if totalMergeLen+len(hit) > cfg.MaxMergeChars {
									log.Printf("[paged-proxy] Reached max_merge_chars (%d); capping additional extracts to protect 8K Attention KV", cfg.MaxMergeChars)
									break
								}
								hits = append(hits, hit)
								totalMergeLen += len(hit)
							}
						}

						if len(hits) > 0 {
							merged := cfg.MergePromptPrefix + "\n\n" + strings.Join(hits, "\n\n") + "\n\nUser Question: " + question
							if lastMsg, ok := msgs[lastIdx].(map[string]interface{}); ok {
								lastMsg["content"] = merged
							}
						} else if hasCurrentDoc {
							merged := "No exact matches were found across the document pages for: " + question
							if lastMsg, ok := msgs[lastIdx].(map[string]interface{}); ok {
								lastMsg["content"] = merged
							}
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
