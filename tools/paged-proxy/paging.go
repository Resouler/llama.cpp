package main

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
	"unicode/utf8"
)

type ChatMessage struct {
	Role       string        `json:"role"`
	Content    interface{}   `json:"content"`
	Name       string        `json:"name,omitempty"`
	ToolCallID string        `json:"tool_call_id,omitempty"`
	ToolCalls  []interface{} `json:"tool_calls,omitempty"`
}

type ChatRequest struct {
	Model              string                 `json:"model"`
	Messages           []ChatMessage          `json:"messages"`
	MaxTokens          int                    `json:"max_tokens,omitempty"`
	Temperature        *float64               `json:"temperature,omitempty"`
	Stream             bool                   `json:"stream,omitempty"`
	Tools              []interface{}          `json:"tools,omitempty"`
	ChatTemplateKwargs map[string]interface{} `json:"chat_template_kwargs,omitempty"`
}

type ChatResponse struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Role             string        `json:"role"`
			Content          string        `json:"content"`
			ReasoningContent string        `json:"reasoning_content"`
			ToolCalls        []interface{} `json:"tool_calls,omitempty"`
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
	norm := strings.TrimSpace(strings.ReplaceAll(raw, "\r\n", "\n"))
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
		} else if nl := strings.IndexByte(text[nextStart:end], '\n'); nl >= 0 && nextStart+nl+1 < end {
			nextStart += nl + 1
		} else {
			for nextStart < end && !utf8.RuneStart(text[nextStart]) {
				nextStart++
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
			score, distinct, pLow := 0.0, 0, pagesLower[i]
			for k, kw := range keywords {
				if df[k] == 0 {
					continue
				}
				idf := math.Log(1.0 + nPages/float64(1+df[k]))
				lkw := strings.ToLower(kw)
				cntLow := strings.Count(pLow, lkw)
				if cntLow == 0 {
					continue
				}
				distinct++
				if cntExact := strings.Count(p, kw); cntExact > 0 {
					score += (1.0 + math.Log(float64(cntExact))) * 2.0 * idf
				} else {
					score += (1.0 + math.Log(float64(cntLow))) * 0.8 * idf
				}
			}
			if distinct > 0 {
				scored = append(scored, scoredFloat{idx: i, score: score + 2.5*float64(distinct)})
			}
		}
		if len(scored) > 0 {
			sort.SliceStable(scored, func(i, j int) bool { return scored[i].score > scored[j].score })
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

func queryPage(cfg ProxyConfig, backendURL, model, pinnedSys string, pageIdx, totalPages int, pageText, question string) string {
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
	resp, err := client.Post(backendURL+"/v1/chat/completions", "application/json", bytes.NewReader(raw))
	if err != nil {
		log.Printf("[paged-proxy] page %d/%d error (%s): %v", pageIdx, totalPages, backendURL, err)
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

func sweepPagesConcurrent(cfg ProxyConfig, pm *PageManager, model, pinnedSys string, allPages []string, targetIndices []int, question string) ([]string, int) {
	backends := cfg.ActiveBackends()
	if len(backends) == 0 {
		backends = []string{cfg.Backend}
	}
	results := make([]string, len(targetIndices))
	if len(backends) == 1 {
		for pos, idx := range targetIndices {
			pm.RegisterPage(fmt.Sprintf("page_%d/%d", idx+1, len(allPages)), allPages[idx], 0, false, cfg)
			results[pos] = queryPage(cfg, backends[0], model, pinnedSys, idx+1, len(allPages), allPages[idx], question)
		}
	} else {
		var wg sync.WaitGroup
		sem := make(chan struct{}, len(backends))
		for pos, idx := range targetIndices {
			wg.Add(1)
			go func(p, pageIdx int, be string) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				pm.RegisterPage(fmt.Sprintf("page_%d/%d", pageIdx+1, len(allPages)), allPages[pageIdx], p%len(backends), false, cfg)
				results[p] = queryPage(cfg, be, model, pinnedSys, pageIdx+1, len(allPages), allPages[pageIdx], question)
			}(pos, idx, backends[pos%len(backends)])
		}
		wg.Wait()
	}

	var hits []string
	totalLen := 0
	for _, r := range results {
		if r == "" {
			continue
		}
		if totalLen+len(r) > cfg.MaxMergeChars {
			break
		}
		hits = append(hits, r)
		totalLen += len(r)
	}
	return hits, totalLen
}

// --- Part 2: Page 0 Pinning, Two-Tier Hot RAM + Gzip Cold Disk, Checkpoints ---

type VirtualPage struct {
	ID             string    `json:"id"`
	Hash           string    `json:"hash"`
	Label          string    `json:"label"`
	Chars          int       `json:"chars"`
	EstTokens      int       `json:"est_tokens"`
	PrefixTokens   int       `json:"prefix_tokens"`
	SlotID         int       `json:"slot_id"`
	Tier           string    `json:"tier"` // pinned | hot_ram | cold_disk | evicted
	ColdPath       string    `json:"cold_path,omitempty"`
	Pinned         bool      `json:"pinned"`
	Hits           uint64    `json:"hits"`
	LastUsed       time.Time `json:"last_used"`
	RollingSummary string    `json:"rolling_summary,omitempty"`
	FilePaths      []string  `json:"file_paths,omitempty"`
	Identifiers    []string  `json:"identifiers,omitempty"`
	rawData        []byte
}

type KVCheckpoint struct {
	Name      string    `json:"name"`
	CreatedAt time.Time `json:"created_at"`
	PageID    string    `json:"page_id"`
	Tokens    int       `json:"tokens"`
	SlotFile  string    `json:"slot_file"`
}

type PageManager struct {
	mu                 sync.RWMutex
	pagesDir           string
	pages              map[string]*VirtualPage
	order              []string
	page0ID            string
	page0Hash          string
	page0Tokens        int
	activePageID       string
	symbols            map[string][]string
	checkpoints        map[string]KVCheckpoint
	totalVirtualTokens int
	lastSinkChars      atomic.Int64
	lastWindowChars    atomic.Int64
	prebakeCount       atomic.Uint64
	fullWriteGuards    atomic.Uint64
	symbolBounces      atomic.Uint64
}

func NewPageManager(pagesDir string) *PageManager {
	if strings.TrimSpace(pagesDir) == "" {
		pagesDir = "pages"
	}
	_ = os.MkdirAll(pagesDir, 0755)
	return &PageManager{
		pagesDir:    pagesDir,
		pages:       make(map[string]*VirtualPage),
		symbols:     make(map[string][]string),
		checkpoints: make(map[string]KVCheckpoint),
	}
}

func EstimateTokens(text string) int {
	if text == "" {
		return 0
	}
	return int(math.Ceil(float64(len(text)) / 3.2))
}

func (pm *PageManager) EnsurePage0(prefixText string, cfg ProxyConfig) (int, bool) {
	sum := sha256.Sum256([]byte(prefixText))
	h := hex.EncodeToString(sum[:])
	toks := EstimateTokens(prefixText)

	pm.mu.Lock()
	if pm.page0Hash == h && pm.page0ID != "" {
		if p0, ok := pm.pages[pm.page0ID]; ok {
			p0.Hits++
			p0.LastUsed = time.Now()
		}
		pm.mu.Unlock()
		return toks, false
	}
	if pm.page0ID != "" {
		if old, ok := pm.pages[pm.page0ID]; ok {
			pm.totalVirtualTokens -= old.EstTokens
			delete(pm.pages, pm.page0ID)
		}
	}
	id := "page0_" + h[:8]
	p0 := &VirtualPage{
		ID:             id,
		Hash:           h,
		Label:          "Page 0 (Pinned Prefix)",
		Chars:          len(prefixText),
		EstTokens:      toks,
		SlotID:         0,
		Tier:           "pinned",
		Pinned:         true,
		Hits:           1,
		LastUsed:       time.Now(),
		RollingSummary: "Pinned system instructions and workspace symbol ledger",
		rawData:        []byte(prefixText),
	}
	pm.pages[id] = p0
	pm.page0ID = id
	pm.page0Hash = h
	pm.page0Tokens = toks
	pm.totalVirtualTokens += toks
	found := false
	for _, oid := range pm.order {
		if oid == id {
			found = true
			break
		}
	}
	if !found {
		pm.order = append([]string{id}, pm.order...)
	}
	pm.mu.Unlock()

	go bestEffortSlotAction(cfg.Backend, 0, "save", id)
	return toks, true
}

func (pm *PageManager) RegisterPage(label, content string, slotID int, pinned bool, cfg ProxyConfig) VirtualPage {
	sum := sha256.Sum256([]byte(content))
	tag := hex.EncodeToString(sum[:8])
	tokens := EstimateTokens(content)
	files := pathLineRegex.FindAllString(content, 12)
	idents := extractIdentifiers(content, 20)
	summary := content
	if len(summary) > 240 {
		summary = summary[:240]
	}

	pm.mu.Lock()
	if existing, ok := pm.pages[tag]; ok {
		existing.Hits++
		existing.LastUsed = time.Now()
		if existing.Tier == "cold_disk" || existing.Tier == "evicted" {
			existing.Tier = "hot_ram"
			existing.rawData = []byte(content)
		}
		pm.activePageID = tag
		res := *existing
		pm.mu.Unlock()
		return res
	}

	vp := &VirtualPage{
		ID:             tag,
		Hash:           hex.EncodeToString(sum[:]),
		Label:          label,
		Chars:          len(content),
		EstTokens:      tokens,
		PrefixTokens:   pm.page0Tokens,
		SlotID:         slotID,
		Tier:           "hot_ram",
		Pinned:         pinned,
		Hits:           1,
		LastUsed:       time.Now(),
		RollingSummary: summary,
		FilePaths:      files,
		Identifiers:    idents,
		rawData:        []byte(content),
	}
	pm.pages[tag] = vp
	pm.order = append(pm.order, tag)
	pm.activePageID = tag
	pm.totalVirtualTokens += tokens

	// Enforce Hot RAM ring buffer -> async gzip cold tiering.
	var toCompress []*VirtualPage
	hotCount := 0
	for _, id := range pm.order {
		if p, ok := pm.pages[id]; ok && !p.Pinned && p.Tier == "hot_ram" {
			hotCount++
		}
	}
	for hotCount > cfg.V3Part2.HotRAMPages {
		demoted := false
		for _, id := range pm.order {
			if p, ok := pm.pages[id]; ok && !p.Pinned && p.Tier == "hot_ram" && id != tag {
				p.Tier = "cold_disk"
				p.ColdPath = filepath.Join(pm.pagesDir, "page_"+p.ID+".bin.gz")
				toCompress = append(toCompress, p)
				hotCount--
				demoted = true
				break
			}
		}
		if !demoted {
			break
		}
	}

	// Evict oldest pages beyond 262k pool limit.
	for pm.totalVirtualTokens > cfg.MaxVirtualTokens && len(pm.order) > 1 {
		evicted := false
		for i, id := range pm.order {
			if cand, ok := pm.pages[id]; ok && !cand.Pinned && id != tag {
				pm.totalVirtualTokens -= cand.EstTokens
				delete(pm.pages, id)
				pm.order = append(pm.order[:i], pm.order[i+1:]...)
				go bestEffortSlotAction(cfg.Backend, cand.SlotID, "erase", cand.ID)
				evicted = true
				break
			}
		}
		if !evicted {
			break
		}
	}
	res := *vp
	pm.mu.Unlock()

	for _, p := range toCompress {
		rawCopy := append([]byte(nil), p.rawData...)
		coldPath := p.ColdPath
		id := p.ID
		compressFn := func() {
			if cfg.V3Part2.ColdDiskCompress {
				_ = writeGzipPage(coldPath, rawCopy)
			} else {
				_ = os.WriteFile(coldPath, rawCopy, 0644)
			}
			pm.mu.Lock()
			if cur, ok := pm.pages[id]; ok && cur.Tier == "cold_disk" {
				cur.rawData = nil
			}
			pm.mu.Unlock()
		}
		go compressFn()
	}
	return res
}

func writeGzipPage(path string, data []byte) error {
	_ = os.MkdirAll(filepath.Dir(path), 0755)
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	gw := gzip.NewWriter(f)
	_, wErr := gw.Write(data)
	cErr := gw.Close()
	fErr := f.Close()
	if wErr != nil {
		return wErr
	}
	if cErr != nil {
		return cErr
	}
	return fErr
}

func readGzipPage(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gr, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	defer gr.Close()
	return io.ReadAll(gr)
}

func (pm *PageManager) RestorePageData(id, backend string) ([]byte, string, error) {
	pm.mu.RLock()
	vp, ok := pm.pages[id]
	if !ok {
		pm.mu.RUnlock()
		return nil, "", fmt.Errorf("page %s not found", id)
	}
	if len(vp.rawData) > 0 {
		cp := append([]byte(nil), vp.rawData...)
		tier := vp.Tier
		pm.mu.RUnlock()
		return cp, tier, nil
	}
	coldPath := vp.ColdPath
	slotID := vp.SlotID
	pm.mu.RUnlock()

	data, err := readGzipPage(coldPath)
	if err != nil {
		data, err = os.ReadFile(coldPath)
		if err != nil {
			return nil, "", err
		}
	}
	pm.mu.Lock()
	if cur, ok := pm.pages[id]; ok {
		cur.rawData = data
		cur.Tier = "hot_ram"
		cur.Hits++
		cur.LastUsed = time.Now()
		pm.activePageID = id
	}
	pm.mu.Unlock()
	go bestEffortSlotAction(backend, slotID, "restore", id)
	return data, "cold_disk_restored", nil
}

func (pm *PageManager) ListPages() ([]VirtualPage, int, int) {
	pm.mu.RLock()
	defer pm.mu.RUnlock()
	out := make([]VirtualPage, 0, len(pm.order))
	for _, id := range pm.order {
		if vp, ok := pm.pages[id]; ok {
			out = append(out, *vp)
		}
	}
	return out, pm.totalVirtualTokens, pm.page0Tokens
}

func (pm *PageManager) EvictPage(id, backend string) bool {
	pm.mu.Lock()
	defer pm.mu.Unlock()
	vp, ok := pm.pages[id]
	if !ok || vp.Pinned {
		return false
	}
	pm.totalVirtualTokens -= vp.EstTokens
	if pm.totalVirtualTokens < 0 {
		pm.totalVirtualTokens = 0
	}
	slotID := vp.SlotID
	coldPath := vp.ColdPath
	delete(pm.pages, id)
	for i, oid := range pm.order {
		if oid == id {
			pm.order = append(pm.order[:i], pm.order[i+1:]...)
			break
		}
	}
	if coldPath != "" {
		_ = os.Remove(coldPath)
	}
	go bestEffortSlotAction(backend, slotID, "erase", id)
	return true
}

func (pm *PageManager) SaveCheckpoint(name, backend string) KVCheckpoint {
	pm.mu.Lock()
	activeID := pm.activePageID
	if activeID == "" {
		activeID = pm.page0ID
	}
	toks := int(pm.lastSinkChars.Load()+pm.lastWindowChars.Load()) / 3
	ck := KVCheckpoint{
		Name:      name,
		CreatedAt: time.Now(),
		PageID:    activeID,
		Tokens:    toks,
		SlotFile:  "ckpt_" + sanitizeName(name),
	}
	pm.checkpoints[name] = ck
	pm.mu.Unlock()
	go bestEffortSlotAction(backend, 0, "save", ck.SlotFile)
	return ck
}

func (pm *PageManager) RewindCheckpoint(name, backend string) (KVCheckpoint, bool) {
	pm.mu.RLock()
	ck, ok := pm.checkpoints[name]
	pm.mu.RUnlock()
	if !ok {
		return KVCheckpoint{}, false
	}
	go bestEffortSlotAction(backend, 0, "restore", ck.SlotFile)
	return ck, true
}

func (pm *PageManager) ListCheckpoints() []KVCheckpoint {
	pm.mu.RLock()
	defer pm.mu.RUnlock()
	out := make([]KVCheckpoint, 0, len(pm.checkpoints))
	for _, ck := range pm.checkpoints {
		out = append(out, ck)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt.After(out[j].CreatedAt) })
	return out
}

func sanitizeName(s string) string {
	var sb strings.Builder
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-' {
			sb.WriteRune(r)
		}
	}
	if sb.Len() == 0 {
		return "default"
	}
	return sb.String()
}

func bestEffortSlotAction(backend string, slotID int, action, pageID string) {
	if strings.TrimSpace(backend) == "" {
		return
	}
	client := &http.Client{Timeout: 2 * time.Second}
	payload, _ := json.Marshal(map[string]string{"filename": fmt.Sprintf("page_%s.bin", pageID)})
	req, err := http.NewRequest(http.MethodPost, fmt.Sprintf("%s/slots/%d?action=%s", strings.TrimRight(backend, "/"), slotID, action), bytes.NewReader(payload))
	if err != nil {
		return
	}
	req.Header.Set("Content-Type", "application/json")
	if resp, err := client.Do(req); err == nil {
		resp.Body.Close()
	}
}

var sigRegex = regexp.MustCompile(`^(?:export\s+)?(?:async\s+)?(?:func|def|class|struct|type|interface)\s+[A-Za-z_][A-Za-z0-9_]*[^\n{;]*`)
var errLineRegex = regexp.MustCompile(`(?i)(error:|fail:|panic:|undefined:|traceback|exception|exit status|syntaxerror)`)
var pathLineRegex = regexp.MustCompile(`([A-Za-z0-9_./\\-]+\.(?:go|py|ts|tsx|js|cpp|cc|h|hpp|rs|md|json))`)
var identRegex = regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]{3,}`)

func extractIdentifiers(content string, limit int) []string {
	seen := make(map[string]bool)
	var out []string
	for _, m := range identRegex.FindAllString(content, limit*3) {
		if !seen[m] {
			seen[m] = true
			out = append(out, m)
			if len(out) >= limit {
				break
			}
		}
	}
	return out
}

func (pm *PageManager) ExtractAndRecordSymbols(filePath, content string) {
	if filePath == "" || content == "" {
		return
	}
	var sigs []string
	seen := make(map[string]bool)
	for _, line := range strings.Split(content, "\n") {
		trimmed := strings.TrimSpace(line)
		if m := sigRegex.FindString(trimmed); m != "" {
			clean := strings.TrimSpace(strings.TrimSuffix(m, "{"))
			if len(clean) > 96 {
				clean = clean[:96]
			}
			if !seen[clean] {
				seen[clean] = true
				sigs = append(sigs, clean)
				if len(sigs) >= 16 {
					break
				}
			}
		}
	}
	if len(sigs) == 0 {
		return
	}
	pm.mu.Lock()
	pm.symbols[filePath] = sigs
	pm.mu.Unlock()
}

func (pm *PageManager) BuildSymbolLedger(maxChars int) string {
	pm.mu.RLock()
	defer pm.mu.RUnlock()
	if len(pm.symbols) == 0 || maxChars <= 0 {
		return ""
	}
	keys := make([]string, 0, len(pm.symbols))
	for k := range pm.symbols {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var sb strings.Builder
	sb.WriteString("[WORKSPACE SYMBOL LEDGER]\n")
	for _, f := range keys {
		entry := fmt.Sprintf("%s: %s\n", f, strings.Join(pm.symbols[f], " | "))
		if sb.Len()+len(entry) > maxChars {
			break
		}
		sb.WriteString(entry)
	}
	return strings.TrimSpace(sb.String())
}

func compactToolOutput(raw string, maxChars int) (string, bool) {
	hasErr := errLineRegex.MatchString(raw) || strings.Contains(raw, "EXIT_CODE:") && !strings.Contains(raw, "EXIT_CODE: 0")
	if len(raw) <= maxChars {
		return raw, hasErr
	}
	var errLines []string
	for _, ln := range strings.Split(raw, "\n") {
		if errLineRegex.MatchString(ln) {
			errLines = append(errLines, strings.TrimSpace(ln))
			if len(errLines) >= 12 {
				break
			}
		}
	}
	headLen, tailLen := maxChars/3, maxChars/3
	var sb strings.Builder
	sb.WriteString(raw[:headLen])
	sb.WriteString("\n...[truncated tool output]...\n")
	if len(errLines) > 0 {
		sb.WriteString("[Extracted Diagnostics]\n")
		sb.WriteString(strings.Join(errLines, "\n"))
		sb.WriteString("\n")
	}
	sb.WriteString(raw[len(raw)-tailLen:])
	res := sb.String()
	if len(res) > maxChars {
		res = res[:maxChars]
	}
	return res, hasErr
}

func inferToolFilePath(msgs []interface{}, idx int) string {
	m, ok := msgs[idx].(map[string]interface{})
	if !ok {
		return ""
	}
	toolCallID, _ := m["tool_call_id"].(string)
	for j := idx - 1; j >= 0 && j >= idx-3; j-- {
		prev, ok := msgs[j].(map[string]interface{})
		if !ok {
			continue
		}
		if tcs, ok := prev["tool_calls"].([]interface{}); ok {
			for _, tc := range tcs {
				tcm, ok := tc.(map[string]interface{})
				if !ok {
					continue
				}
				if tid, _ := tcm["id"].(string); toolCallID == "" || tid == toolCallID {
					if fn, ok := tcm["function"].(map[string]interface{}); ok {
						name, _ := fn["name"].(string)
						args, _ := fn["arguments"].(string)
						if strings.Contains(strings.ToLower(name), "read") || strings.Contains(strings.ToLower(name), "view") || strings.Contains(strings.ToLower(name), "scan") {
							if match := pathLineRegex.FindString(args); match != "" {
								return match
							}
						}
					}
				}
			}
		}
	}
	return ""
}

func (pm *PageManager) CompactAgentMessages(generic map[string]interface{}, cfg ProxyConfig, oracleRemaining, oracleLimit int, lessonsText string) (int, int, bool, string) {
	rawMsgs, ok := generic["messages"].([]interface{})
	if !ok || len(rawMsgs) == 0 {
		return 0, 0, false, ""
	}
	ledger := pm.BuildSymbolLedger(cfg.AgentMode.WorkspaceMapMaxChars)
	var staticSys string
	sysIdx := -1
	for i, item := range rawMsgs {
		m, ok := item.(map[string]interface{})
		if !ok {
			continue
		}
		if role, _ := m["role"].(string); strings.EqualFold(role, "system") {
			sysIdx = i
			staticSys = extractText(m["content"])
			break
		}
	}
	var sinkBuilder strings.Builder
	if staticSys != "" {
		sinkBuilder.WriteString(staticSys)
	}
	if cfg.SimulacrumOracle.Enabled {
		sinkBuilder.WriteString(fmt.Sprintf("\n[ORACLE BUDGET: %d/%d left]", oracleRemaining, oracleLimit))
	}
	if lessonsText != "" {
		sinkBuilder.WriteString("\n[LESSONS]\n")
		sinkBuilder.WriteString(lessonsText)
	}
	if ledger != "" {
		sinkBuilder.WriteString("\n\n")
		sinkBuilder.WriteString(ledger)
	}
	sinkStr := sinkBuilder.String()
	if len(sinkStr) > cfg.MaxPinnedChars {
		sinkStr = sinkStr[:cfg.MaxPinnedChars]
	}
	if cfg.V3Part2.PinnedPage0 && sinkStr != "" {
		pm.EnsurePage0(sinkStr, cfg)
	}
	if sysIdx >= 0 {
		if m, ok := rawMsgs[sysIdx].(map[string]interface{}); ok {
			m["content"] = sinkStr
		}
	} else if sinkStr != "" {
		rawMsgs = append([]interface{}{map[string]interface{}{"role": "system", "content": sinkStr}}, rawMsgs...)
		sysIdx = 0
	}

	latestReadByFile := make(map[string]int)
	fileAtIdx := make(map[int]string)
	hasRecentErr := false
	for i, item := range rawMsgs {
		m, ok := item.(map[string]interface{})
		if !ok {
			continue
		}
		if role, _ := m["role"].(string); strings.EqualFold(role, "tool") {
			txt := extractText(m["content"])
			if f := inferToolFilePath(rawMsgs, i); f != "" {
				fileAtIdx[i] = f
				latestReadByFile[f] = i
				pm.ExtractAndRecordSymbols(f, txt)
			}
			compacted, isErr := compactToolOutput(txt, cfg.AgentMode.ToolOutputMaxChars)
			if i >= len(rawMsgs)-3 && isErr {
				hasRecentErr = true
			}
			m["content"] = compacted
		}
	}
	for idx, f := range fileAtIdx {
		if latest, ok := latestReadByFile[f]; ok && idx < latest {
			if m, ok := rawMsgs[idx].(map[string]interface{}); ok {
				m["content"] = fmt.Sprintf("[Superseded read of %s; see latest state / workspace symbol ledger]", f)
			}
		}
	}

	budget := cfg.AgentMode.SlidingWindowCharBudget
	totalPostSys := func(list []interface{}) int {
		sum := 0
		for _, item := range list {
			if m, ok := item.(map[string]interface{}); ok {
				if r, _ := m["role"].(string); !strings.EqualFold(r, "system") {
					sum += len(extractText(m["content"])) + 48
				}
			}
		}
		return sum
	}
	firstUserIdx := -1
	for i, item := range rawMsgs {
		if m, ok := item.(map[string]interface{}); ok {
			if r, _ := m["role"].(string); strings.EqualFold(r, "user") {
				firstUserIdx = i
				break
			}
		}
	}
	var evictedBuf strings.Builder
	for totalPostSys(rawMsgs) > budget && len(rawMsgs) > 4 {
		dropIdx := -1
		for i := 0; i < len(rawMsgs)-2; i++ {
			if i == sysIdx || i == firstUserIdx {
				continue
			}
			dropIdx = i
			break
		}
		if dropIdx < 0 {
			break
		}
		if dm, ok := rawMsgs[dropIdx].(map[string]interface{}); ok {
			evictedBuf.WriteString(extractText(dm["content"]))
			evictedBuf.WriteString("\n")
		}
		rawMsgs = append(rawMsgs[:dropIdx], rawMsgs[dropIdx+1:]...)
		if firstUserIdx > dropIdx {
			firstUserIdx--
		}
	}
	if evictedBuf.Len() > 0 {
		pm.RegisterPage("archived_turns", evictedBuf.String(), 0, false, cfg)
	}

	winChars := totalPostSys(rawMsgs)
	generic["messages"] = rawMsgs
	pm.lastSinkChars.Store(int64(len(sinkStr)))
	pm.lastWindowChars.Store(int64(winChars))
	return len(sinkStr), winChars, hasRecentErr, sinkStr
}

func (pm *PageManager) CheckFullWriteGuard(toolName, argsJSON string, maxLines int) (bool, string) {
	ln := strings.ToLower(toolName)
	if !strings.Contains(ln, "write") && !strings.Contains(ln, "create") {
		return false, ""
	}
	var args map[string]interface{}
	if json.Unmarshal([]byte(argsJSON), &args) != nil {
		return false, ""
	}
	filePath, _ := args["file_path"].(string)
	if filePath == "" {
		filePath, _ = args["path"].(string)
	}
	content, _ := args["content"].(string)
	if filePath == "" || content == "" {
		return false, ""
	}
	existing, err := os.ReadFile(filePath)
	if err != nil {
		return false, ""
	}
	existingLines := strings.Count(string(existing), "\n") + 1
	writeLines := strings.Count(content, "\n") + 1
	if existingLines > maxLines && writeLines > maxLines {
		pm.fullWriteGuards.Add(1)
		return true, fmt.Sprintf("[paged-proxy guard] Blocked full-file rewrite of %s (%d existing lines > %d max_full_write_lines). Use a targeted diff/edit tool instead.", filePath, existingLines, maxLines)
	}
	return false, ""
}

func (pm *PageManager) CheckSymbolCrossCheck(toolName, argsJSON string) (bool, string) {
	ln := strings.ToLower(toolName)
	if !strings.Contains(ln, "edit") && !strings.Contains(ln, "patch") && !strings.Contains(ln, "write") {
		return false, ""
	}
	pm.mu.RLock()
	defer pm.mu.RUnlock()
	for _, sigs := range pm.symbols {
		for _, s := range sigs {
			fields := strings.Fields(s)
			if len(fields) >= 2 {
				name := strings.Split(fields[1], "(")[0]
				if len(name) >= 5 && (strings.Contains(argsJSON, name+"_v2") || strings.Contains(argsJSON, strings.ToLower(name)+"_helper")) {
					pm.symbolBounces.Add(1)
					return true, fmt.Sprintf("[paged-proxy symbol cross-check] Verify exact symbol '%s' from Workspace Symbol Ledger before editing.", name)
				}
			}
		}
	}
	return false, ""
}

func (pm *PageManager) RunPagedScanTool(cfg ProxyConfig, model, pinnedSys, argsJSON string) string {
	var args struct {
		FilePath string `json:"file_path"`
		Query    string `json:"query"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil || strings.TrimSpace(args.FilePath) == "" {
		return "Error: paged_scan_file requires JSON arguments {\"file_path\": \"...\", \"query\": \"...\"}"
	}
	data, err := os.ReadFile(filepath.Clean(args.FilePath))
	if err != nil {
		return fmt.Sprintf("Error reading %s: %v", args.FilePath, err)
	}
	pm.ExtractAndRecordSymbols(args.FilePath, string(data))
	effChars := effectivePageBudget(cfg.PageChars, len(pinnedSys))
	pages := splitPages(string(data), effChars, cfg.OverlapChars)
	if len(pages) == 0 {
		return fmt.Sprintf("File %s is empty.", args.FilePath)
	}
	q := strings.TrimSpace(args.Query)
	if q == "" {
		q = "Extract key definitions, signatures, and logic."
	}
	indices := selectRelevantPages(pages, q, cfg.MaxHitPages)
	hits, _ := sweepPagesConcurrent(cfg, pm, model, pinnedSys, pages, indices, q)
	if len(hits) == 0 {
		return fmt.Sprintf("No exact matches found across %s (%d pages) for: %s", args.FilePath, len(pages), q)
	}
	out := cfg.MergePromptPrefix + "\n\n" + strings.Join(hits, "\n\n")
	if len(out) > cfg.MaxMergeChars {
		out = out[:cfg.MaxMergeChars]
	}
	return out
}

func (pm *PageManager) PrebakeWorkspace(cfg ProxyConfig) {
	out, err := exec.Command("git", "diff", "--name-only").Output()
	if err != nil {
		return
	}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f := strings.TrimSpace(line)
		if f == "" {
			continue
		}
		data, rErr := os.ReadFile(f)
		if rErr != nil || len(data) == 0 {
			continue
		}
		pm.ExtractAndRecordSymbols(f, string(data))
		for i, p := range splitPages(string(data), cfg.PageChars, cfg.OverlapChars) {
			pm.RegisterPage(fmt.Sprintf("prebake:%s#%d", f, i+1), p, 0, false, cfg)
			pm.prebakeCount.Add(1)
		}
	}
}