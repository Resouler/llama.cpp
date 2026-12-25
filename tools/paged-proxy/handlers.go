package main

import (
	"bufio"
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

//go:embed dashboard.html
var embeddedDashboardHTML string

type OracleQuota struct {
	Date string `json:"date"`
	Used int    `json:"used"`
}

type FIFOQueue struct {
	mu      sync.Mutex
	waiters []chan struct{}
	active  bool
	depth   atomic.Int64
}

func (q *FIFOQueue) Acquire(ctx context.Context) bool {
	q.mu.Lock()
	if !q.active && len(q.waiters) == 0 {
		q.active = true
		q.mu.Unlock()
		return true
	}
	ch := make(chan struct{}, 1)
	q.waiters = append(q.waiters, ch)
	q.depth.Store(int64(len(q.waiters)))
	q.mu.Unlock()

	select {
	case <-ch:
		return true
	case <-ctx.Done():
		q.mu.Lock()
		removed := false
		for i, w := range q.waiters {
			if w == ch {
				q.waiters = append(q.waiters[:i], q.waiters[i+1:]...)
				removed = true
				break
			}
		}
		q.depth.Store(int64(len(q.waiters)))
		q.mu.Unlock()
		if !removed {
			select {
			case <-ch:
				q.Release()
			default:
			}
		}
		return false
	}
}

func (q *FIFOQueue) Release() {
	q.mu.Lock()
	if len(q.waiters) > 0 {
		next := q.waiters[0]
		q.waiters = q.waiters[1:]
		q.depth.Store(int64(len(q.waiters)))
		q.mu.Unlock()
		next <- struct{}{}
		return
	}
	q.active = false
	q.depth.Store(0)
	q.mu.Unlock()
}

type ProxyServer struct {
	cfgStore        *ConfigStore
	pm              *PageManager
	stats           *StatsStore
	wd              *Watchdog
	fifo            *FIFOQueue
	loopBreaker     *LoopBreaker
	gpuBusy         atomic.Bool
	activeMode      atomic.Value
	lastGPUActivity atomic.Int64
	nudgeFlag       atomic.Bool
	startTime       time.Time
	reqMapReduce    atomic.Uint64
	reqAgent        atomic.Uint64
	nudgeCount      atomic.Uint64
	oracleMu        sync.Mutex
	xrayMu          sync.RWMutex
	lastXRay        TurnXRay
}

func NewProxyServer(cs *ConfigStore, pm *PageManager, ss *StatsStore, wd *Watchdog) *ProxyServer {
	s := &ProxyServer{
		cfgStore:    cs,
		pm:          pm,
		stats:       ss,
		wd:          wd,
		fifo:        &FIFOQueue{},
		loopBreaker: NewLoopBreaker(),
		startTime:   time.Now(),
	}
	s.activeMode.Store("idle")
	s.lastGPUActivity.Store(time.Now().UnixNano())
	return s
}

func (s *ProxyServer) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.handleRootOrProxy)
	mux.HandleFunc("/health", s.handleHealth)
	mux.HandleFunc("/stats", s.handleStatus)
	mux.HandleFunc("/v1/status", s.handleStatus)
	mux.HandleFunc("/v1/pages", s.handlePages)
	mux.HandleFunc("/v1/checkpoints", s.handleCheckpoints)
	mux.HandleFunc("/v1/config", s.handleConfig)
	mux.HandleFunc("/v1/messages", s.handleAnthropicMessages)
	mux.HandleFunc("/v1/sleep", s.handleSleep)
	mux.HandleFunc("/v1/wake", s.handleWake)
	mux.HandleFunc("/v1/debug-bundle", s.handleDebugBundle)
	mux.HandleFunc("/nudge", s.handleNudge)
	return mux
}

func (s *ProxyServer) StartIdlePrebaker(ctx context.Context) {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			cfg := s.cfgStore.Get()
			if s.gpuBusy.Load() || s.wd.IsSleeping() {
				continue
			}
			idleFor := time.Since(time.Unix(0, s.lastGPUActivity.Load()))
			if idleFor >= time.Duration(cfg.IdlePrebakeSeconds)*time.Second {
				s.pm.PrebakeWorkspace(cfg)
				s.lastGPUActivity.Store(time.Now().UnixNano())
			}
		}
	}
}

func (s *ProxyServer) loadOracleQuota(cfg ProxyConfig) (OracleQuota, int) {
	today := time.Now().Format("2006-01-02")
	q := OracleQuota{Date: today, Used: 0}
	if data, err := os.ReadFile(cfg.SimulacrumOracle.QuotaFile); err == nil {
		var parsed OracleQuota
		if json.Unmarshal(data, &parsed) == nil && parsed.Date == today {
			q = parsed
		}
	}
	rem := cfg.SimulacrumOracle.DailyLimit - q.Used
	if rem < 0 {
		rem = 0
	}
	return q, rem
}

func loadLessonsText(cfg ProxyConfig) string {
	data, err := os.ReadFile(cfg.SimulacrumOracle.LessonsFile)
	if err != nil {
		return ""
	}
	txt := strings.TrimSpace(string(data))
	if len(txt) > cfg.SimulacrumOracle.MaxLessonsChars {
		txt = txt[len(txt)-cfg.SimulacrumOracle.MaxLessonsChars:]
	}
	return txt
}

func (s *ProxyServer) buildStatusMap() map[string]interface{} {
	cfg := s.cfgStore.Get()
	pages, virtToks, page0Toks := s.pm.ListPages()
	s.oracleMu.Lock()
	quota, rem := s.loadOracleQuota(cfg)
	s.oracleMu.Unlock()

	sinkChars := s.pm.lastSinkChars.Load()
	winChars := s.pm.lastWindowChars.Load()
	estAttToks := EstimateTokens(strings.Repeat("x", int(sinkChars+winChars)))

	s.xrayMu.RLock()
	xray := s.lastXRay
	s.xrayMu.RUnlock()

	return map[string]interface{}{
		"uptime_seconds":               int(time.Since(s.startTime).Seconds()),
		"active_mode":                  s.activeMode.Load(),
		"gpu_busy":                     s.gpuBusy.Load(),
		"gpu_sleeping":                 s.wd.IsSleeping(),
		"queue_depth":                  s.fifo.depth.Load(),
		"passthrough_mode":             cfg.V3Part2.PassthroughMode,
		"requests_map_reduce":          s.reqMapReduce.Load(),
		"requests_agent":               s.reqAgent.Load(),
		"current_sink_chars":           sinkChars,
		"current_sliding_window_chars": winChars,
		"est_attention_tokens":         estAttToks,
		"attention_window_tokens":      cfg.AttentionWindowTokens,
		"page0_tokens":                 page0Toks,
		"virtual_tokens_used":          virtToks,
		"max_virtual_tokens":           cfg.MaxVirtualTokens,
		"virtual_pages_count":          len(pages),
		"nudge_events_triggered":       s.nudgeCount.Load(),
		"full_write_guards_triggered":  s.pm.fullWriteGuards.Load(),
		"symbol_crosscheck_bounces":    s.pm.symbolBounces.Load(),
		"prebake_cache_warmed_pages":   s.pm.prebakeCount.Load(),
		"watchdog_restarts":            s.wd.restarts.Load(),
		"support_url":                  cfg.SupportURL,
		"last_turn_xray":               xray,
		"lifetime_stats":               s.stats.Get(),
		"checkpoints":                  s.pm.ListCheckpoints(),
		"oracle_quota": map[string]interface{}{
			"date":      quota.Date,
			"used":      quota.Used,
			"limit":     cfg.SimulacrumOracle.DailyLimit,
			"remaining": rem,
		},
	}
}

func (s *ProxyServer) handleDashboard(w http.ResponseWriter, r *http.Request) {
	cfg := s.cfgStore.Get()
	html := embeddedDashboardHTML
	if strings.TrimSpace(cfg.DashboardFile) != "" {
		if disk, err := os.ReadFile(cfg.DashboardFile); err == nil {
			html = string(disk)
		}
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, _ = io.WriteString(w, html)
}

func (s *ProxyServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	cfg := s.cfgStore.Get()
	beHealthy := false
	if !s.wd.IsSleeping() {
		client := &http.Client{Timeout: 2 * time.Second}
		if resp, err := client.Get(cfg.Backend + "/health"); err == nil {
			resp.Body.Close()
			beHealthy = resp.StatusCode < 500
		}
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"status":          "ok",
		"active_mode":     s.activeMode.Load(),
		"backend_healthy": beHealthy,
		"gpu_busy":        s.gpuBusy.Load(),
		"gpu_sleeping":    s.wd.IsSleeping(),
	})
}

func (s *ProxyServer) handleStatus(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.buildStatusMap())
}

func (s *ProxyServer) handlePages(w http.ResponseWriter, r *http.Request) {
	cfg := s.cfgStore.Get()
	if r.Method == http.MethodPost {
		var body struct {
			Action string `json:"action"`
			ID     string `json:"id"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		switch body.Action {
		case "evict":
			ok := s.pm.EvictPage(body.ID, cfg.Backend)
			writeJSON(w, http.StatusOK, map[string]interface{}{"evicted": ok, "id": body.ID})
			return
		case "restore":
			_, tier, err := s.pm.RestorePageData(body.ID, cfg.Backend)
			if err != nil {
				http.Error(w, err.Error(), http.StatusNotFound)
				return
			}
			writeJSON(w, http.StatusOK, map[string]interface{}{"restored": true, "id": body.ID, "tier": tier})
			return
		case "prebake":
			s.pm.PrebakeWorkspace(cfg)
			writeJSON(w, http.StatusOK, map[string]interface{}{"prebaked": true})
			return
		}
	}
	pages, virtToks, page0Toks := s.pm.ListPages()
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"virtual_tokens_used": virtToks,
		"max_virtual_tokens":  cfg.MaxVirtualTokens,
		"page0_tokens":        page0Toks,
		"pages":               pages,
	})
}

func (s *ProxyServer) handleCheckpoints(w http.ResponseWriter, r *http.Request) {
	cfg := s.cfgStore.Get()
	if r.Method == http.MethodGet {
		writeJSON(w, http.StatusOK, map[string]interface{}{"checkpoints": s.pm.ListCheckpoints()})
		return
	}
	if r.Method == http.MethodPost {
		var body struct {
			Action string `json:"action"`
			Name   string `json:"name"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if strings.TrimSpace(body.Name) == "" {
			body.Name = fmt.Sprintf("ckpt_%d", time.Now().Unix())
		}
		if body.Action == "rewind" {
			ck, ok := s.pm.RewindCheckpoint(body.Name, cfg.Backend)
			if !ok {
				http.Error(w, "checkpoint not found", http.StatusNotFound)
				return
			}
			writeJSON(w, http.StatusOK, map[string]interface{}{"rewound": true, "checkpoint": ck})
			return
		}
		ck := s.pm.SaveCheckpoint(body.Name, cfg.Backend)
		writeJSON(w, http.StatusOK, map[string]interface{}{"saved": true, "checkpoint": ck})
		return
	}
	http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
}

func (s *ProxyServer) handleConfig(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet {
		writeJSON(w, http.StatusOK, s.cfgStore.Get())
		return
	}
	if r.Method == http.MethodPost || r.Method == http.MethodPut {
		var updated ProxyConfig
		if err := json.NewDecoder(r.Body).Decode(&updated); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err := s.cfgStore.Save(updated); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeJSON(w, http.StatusOK, s.cfgStore.Get())
		return
	}
	http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
}

func (s *ProxyServer) handleSleep(w http.ResponseWriter, r *http.Request) {
	s.wd.SleepGPU("manual_dashboard")
	writeJSON(w, http.StatusOK, map[string]interface{}{"gpu_sleeping": true})
}

func (s *ProxyServer) handleWake(w http.ResponseWriter, r *http.Request) {
	if err := s.wd.EnsureAwake(r.Context()); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{"gpu_sleeping": false})
}

func (s *ProxyServer) handleDebugBundle(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", `attachment; filename="paged_proxy_debug_bundle.zip"`)
	_ = s.wd.WriteDebugBundleZip(w, s.buildStatusMap())
}

func (s *ProxyServer) handleNudge(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	s.nudgeFlag.Store(true)
	writeJSON(w, http.StatusOK, map[string]interface{}{"nudge_armed": true})
}

func (s *ProxyServer) handleRootOrProxy(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/" && r.Method == http.MethodGet {
		s.handleDashboard(w, r)
		return
	}
	if r.URL.Path == "/v1/chat/completions" && r.Method == http.MethodPost {
		s.handleChatCompletions(w, r)
		return
	}
	cfg := s.cfgStore.Get()
	// Speculative cold-page prefetch when client probes /v1/models.
	if r.URL.Path == "/v1/models" && r.Method == http.MethodGet {
		go func() {
			pages, _, _ := s.pm.ListPages()
			for i := len(pages) - 1; i >= 0; i-- {
				if pages[i].Tier == "cold_disk" {
					_, _, _ = s.pm.RestorePageData(pages[i].ID, cfg.Backend)
					break
				}
			}
		}()
	}
	target, err := url.Parse(cfg.Backend)
	if err != nil {
		http.Error(w, "invalid backend URL", http.StatusInternalServerError)
		return
	}
	httputil.NewSingleHostReverseProxy(target).ServeHTTP(w, r)
}

func isMetadataShortCircuit(parsed ChatRequest) (string, bool) {
	if len(parsed.Tools) > 0 || len(parsed.Messages) == 0 {
		return "", false
	}
	last := strings.ToLower(extractText(parsed.Messages[len(parsed.Messages)-1].Content))
	if len(last) > 600 {
		return "", false
	}
	if strings.Contains(last, "3-5 word title") || strings.Contains(last, "concise title") || strings.Contains(last, "generate a title") {
		return "Coding Session", true
	}
	if strings.Contains(last, "follow-up questions") && strings.Contains(last, "json") {
		return `{"follow_ups":[]}`, true
	}
	return "", false
}

func injectVirtualPagedScanTool(generic map[string]interface{}) {
	virtualTool := map[string]interface{}{
		"type": "function",
		"function": map[string]interface{}{
			"name":        "paged_scan_file",
			"description": "Scan a large file page-by-page using verbatim map-reduce extraction without overflowing the active attention window.",
			"parameters": map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"file_path": map[string]interface{}{"type": "string"},
					"query":     map[string]interface{}{"type": "string"},
				},
				"required": []string{"file_path", "query"},
			},
		},
	}
	existing, _ := generic["tools"].([]interface{})
	for _, item := range existing {
		if m, ok := item.(map[string]interface{}); ok {
			if fn, ok := m["function"].(map[string]interface{}); ok && fn["name"] == "paged_scan_file" {
				return
			}
		}
	}
	generic["tools"] = append(existing, virtualTool)
}

func (s *ProxyServer) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	cfg := s.cfgStore.Get()
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	r.Body.Close()

	if cfg.V3Part2.PassthroughMode {
		s.forwardRaw(w, r, cfg.Backend, bodyBytes)
		return
	}

	var generic map[string]interface{}
	var parsed ChatRequest
	if json.Unmarshal(bodyBytes, &generic) != nil || json.Unmarshal(bodyBytes, &parsed) != nil || len(parsed.Messages) == 0 {
		s.forwardRaw(w, r, cfg.Backend, bodyBytes)
		return
	}

	if reply, ok := isMetadataShortCircuit(parsed); ok {
		s.writeShortCircuitResponse(w, parsed, reply)
		return
	}

	if err := s.wd.EnsureAwake(r.Context()); err != nil {
		http.Error(w, "wake failed: "+err.Error(), http.StatusServiceUnavailable)
		return
	}

	// FIFO multi-client queue with instant client-disconnect cancellation.
	if !s.fifo.Acquire(r.Context()) {
		http.Error(w, "request cancelled while queued", http.StatusRequestTimeout)
		return
	}
	s.gpuBusy.Store(true)
	turnStart := time.Now()
	defer func() {
		s.gpuBusy.Store(false)
		s.activeMode.Store("idle")
		s.lastGPUActivity.Store(time.Now().UnixNano())
		s.wd.TouchActivity()
		s.fifo.Release()
	}()

	forceMode := strings.ToLower(strings.TrimSpace(r.Header.Get("X-Proxy-Mode")))
	isAgent := forceMode == "agent" || (forceMode != "map_reduce" && cfg.AgentMode.Enabled && len(parsed.Tools) > 0)

	if isAgent {
		s.activeMode.Store("agent")
		s.reqAgent.Add(1)
		s.handleAgentChat(w, r, cfg, generic, parsed, turnStart)
		return
	}

	s.activeMode.Store("map_reduce")
	s.reqMapReduce.Add(1)
	s.handleMapReduceChat(w, r, cfg, generic, parsed, turnStart)
}

func (s *ProxyServer) handleMapReduceChat(w http.ResponseWriter, r *http.Request, cfg ProxyConfig, generic map[string]interface{}, parsed ChatRequest, turnStart time.Time) {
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
			hits, _ := sweepPagesConcurrent(cfg, s.pm, parsed.Model, pinnedSys, allPages, targetIndices, question)
			if len(hits) > 0 {
				merged := cfg.MergePromptPrefix + "\n\n" + strings.Join(hits, "\n\n") + "\n\nUser Question: " + question
				if lastMsg, ok := msgs[lastIdx].(map[string]interface{}); ok {
					lastMsg["content"] = merged
				}
			} else if hasCurrentDoc {
				if lastMsg, ok := msgs[lastIdx].(map[string]interface{}); ok {
					lastMsg["content"] = "No exact matches were found across the document pages for: " + question
				}
			}
		}
	}
	if _, hasMax := generic["max_tokens"]; !hasMax {
		generic["max_tokens"] = cfg.MaxTokens
	}
	out, _ := json.Marshal(generic)
	s.stats.Record(uint64(len(out)/3), 0.25, 64, time.Since(turnStart).Seconds(), 0, false, false, false)
	s.forwardRaw(w, r, cfg.Backend, out)
}

func (s *ProxyServer) handleAgentChat(w http.ResponseWriter, r *http.Request, cfg ProxyConfig, generic map[string]interface{}, parsed ChatRequest, turnStart time.Time) {
	if cfg.AgentMode.ExposePagedScanTool {
		injectVirtualPagedScanTool(generic)
	}
	prunedSchemaToks := ApplySemanticSchemaDiet(generic, cfg)

	s.oracleMu.Lock()
	_, rem := s.loadOracleQuota(cfg)
	s.oracleMu.Unlock()
	lessons := loadLessonsText(cfg)
	sinkChars, winChars, hasRecentErr, _ := s.pm.CompactAgentMessages(generic, cfg, rem, cfg.SimulacrumOracle.DailyLimit, lessons)

	// Cross-Page Associative BM25 Recall across archived/evicted pages.
	lastUserPrompt := extractText(parsed.Messages[len(parsed.Messages)-1].Content)
	recalledToks := 0
	if match, ok := s.pm.ScoreBM25Recall(lastUserPrompt, cfg); ok {
		recalledToks = match.Tokens
		if msgs, ok := generic["messages"].([]interface{}); ok && len(msgs) > 1 {
			recallMsg := map[string]interface{}{"role": "system", "content": match.Snippet}
			updated := append([]interface{}{msgs[0], recallMsg}, msgs[1:]...)
			generic["messages"] = updated
		}
	}

	attMax := cfg.AttentionWindowTokens
	if attMax <= 0 {
		attMax = 16384
	}
	sinkToks := EstimateTokens(strings.Repeat("x", sinkChars))
	winToks := EstimateTokens(strings.Repeat("x", winChars))
	fillRatio := float64(sinkToks+winToks+recalledToks) / float64(attMax)

	thinkBudget, rotated, policyRule := ApplyThinkingAndRotationPolicy(generic, fillRatio, isComplexPrompt(lastUserPrompt), hasRecentErr, cfg, s.pm)

	s.xrayMu.Lock()
	s.lastXRay = TurnXRay{
		PinnedPrefixTokens:    sinkToks,
		RecalledContextTokens: recalledToks,
		ActiveChatTokens:      winToks,
		PrunedSchemaTokens:    prunedSchemaToks,
		ThinkingCapApplied:    thinkBudget,
		FillRatio:             fillRatio,
		RotatedPage:           rotated,
		PolicyRule:            policyRule,
	}
	s.xrayMu.Unlock()

	kwargs, _ := generic["chat_template_kwargs"].(map[string]interface{})
	if kwargs == nil {
		kwargs = make(map[string]interface{})
	}
	if _, exists := kwargs["thinking_budget"]; !exists {
		kwargs["thinking_budget"] = thinkBudget
	}
	generic["chat_template_kwargs"] = kwargs
	if _, hasMax := generic["max_tokens"]; !hasMax {
		generic["max_tokens"] = cfg.MaxTokens
	}

	if parsed.Stream {
		broke := s.streamAgentWithNudge(w, r.Context(), cfg, generic, parsed.Model)
		s.stats.Record(uint64(sinkToks+winToks+recalledToks), 0.24, 64, time.Since(turnStart).Seconds(), uint64(prunedSchemaToks), recalledToks > 0, rotated, broke)
		return
	}

	pinnedSys := extractPinnedSystem(parsed.Messages, cfg.MaxPinnedChars)
	client := &http.Client{Timeout: time.Duration(cfg.TimeoutSeconds) * time.Second}
	for round := 0; round < 3; round++ {
		payload, _ := json.Marshal(generic)
		req, reqErr := http.NewRequestWithContext(r.Context(), http.MethodPost, cfg.Backend+"/v1/chat/completions", bytes.NewReader(payload))
		if reqErr != nil {
			http.Error(w, reqErr.Error(), http.StatusInternalServerError)
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		rawResp, _ := io.ReadAll(resp.Body)
		resp.Body.Close()

		var cr ChatResponse
		if resp.StatusCode == http.StatusOK && json.Unmarshal(rawResp, &cr) == nil && len(cr.Choices) > 0 && len(cr.Choices[0].Message.ToolCalls) > 0 {
			tcMap, _ := cr.Choices[0].Message.ToolCalls[0].(map[string]interface{})
			fn, _ := tcMap["function"].(map[string]interface{})
			tName, _ := fn["name"].(string)
			tArgs, _ := fn["arguments"].(string)
			tcID, _ := tcMap["id"].(string)

			if tName == "paged_scan_file" {
				scanOut := s.pm.RunPagedScanTool(cfg, parsed.Model, pinnedSys, tArgs)
				msgs, _ := generic["messages"].([]interface{})
				msgs = append(msgs,
					map[string]interface{}{"role": "assistant", "content": cr.Choices[0].Message.Content, "tool_calls": cr.Choices[0].Message.ToolCalls},
					map[string]interface{}{"role": "tool", "tool_call_id": tcID, "name": tName, "content": scanOut},
				)
				generic["messages"] = msgs
				continue
			}
			if cfg.V3Part2.LoopBreaker.Enabled {
				if tripped, msg := s.loopBreaker.RecordAndCheckToolCall(tName, tArgs, cfg.V3Part2.LoopBreaker.MaxIdenticalToolCalls); tripped {
					s.stats.Record(uint64(sinkToks+winToks), 0.24, 16, time.Since(turnStart).Seconds(), uint64(prunedSchemaToks), recalledToks > 0, rotated, true)
					s.writeShortCircuitResponse(w, parsed, msg)
					return
				}
			}
			if blocked, reason := s.pm.CheckFullWriteGuard(tName, tArgs, cfg.MaxFullWriteLines); blocked {
				s.writeShortCircuitResponse(w, parsed, reason)
				return
			}
			if bounce, hint := s.pm.CheckSymbolCrossCheck(tName, tArgs); bounce {
				s.writeShortCircuitResponse(w, parsed, hint)
				return
			}
		}

		s.stats.Record(uint64(sinkToks+winToks+recalledToks), 0.24, 64, time.Since(turnStart).Seconds(), uint64(prunedSchemaToks), recalledToks > 0, rotated, false)
		for k, vv := range resp.Header {
			for _, v := range vv {
				w.Header().Add(k, v)
			}
		}
		w.WriteHeader(resp.StatusCode)
		_, _ = w.Write(rawResp)
		return
	}
}

func (s *ProxyServer) streamAgentWithNudge(w http.ResponseWriter, ctx context.Context, cfg ProxyConfig, generic map[string]interface{}, model string) bool {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)

	client := &http.Client{Timeout: time.Duration(cfg.TimeoutSeconds) * time.Second}
	pivotCue := "\nWait—step back and check a completely different assumption before continuing:\n"
	accumulated := ""
	var thinkWords []string
	nudged := false

	for pass := 0; pass < 3; pass++ {
		if ctx.Err() != nil {
			return nudged
		}
		if pass > 0 {
			msgs, _ := generic["messages"].([]interface{})
			generic["messages"] = append(msgs, map[string]interface{}{"role": "assistant", "content": accumulated + pivotCue})
			generic["temperature"] = 0.85
			accumulated += pivotCue
			thinkWords = nil
			emitSSEDelta(w, flusher, model, pivotCue)
		}

		payload, _ := json.Marshal(generic)
		req, reqErr := http.NewRequestWithContext(ctx, http.MethodPost, cfg.Backend+"/v1/chat/completions", bytes.NewReader(payload))
		if reqErr != nil {
			break
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			if ctx.Err() == nil {
				emitSSEDelta(w, flusher, model, fmt.Sprintf("\n[paged-proxy stream error: %v]", err))
			}
			break
		}

		reader := bufio.NewReader(resp.Body)
		needNudge := false
		inThink := false
		for {
			line, rErr := reader.ReadString('\n')
			if len(line) > 0 {
				trimmed := strings.TrimSpace(line)
				if trimmed == "data: [DONE]" {
					resp.Body.Close()
					_, _ = io.WriteString(w, "data: [DONE]\n\n")
					if flusher != nil {
						flusher.Flush()
					}
					return nudged
				}
				if strings.HasPrefix(trimmed, "data: ") {
					chunkStr := strings.TrimPrefix(trimmed, "data: ")
					deltaTxt, isReason := extractSSEDelta(chunkStr)
					if strings.Contains(deltaTxt, "<think>") {
						inThink = true
					}
					if strings.Contains(deltaTxt, "</think>") {
						inThink = false
					}
					if deltaTxt != "" {
						accumulated += deltaTxt
					}
					if (inThink || isReason) && cfg.AgentMode.NudgeOnLoop && pass < 2 {
						for _, tok := range strings.Fields(deltaTxt) {
							thinkWords = append(thinkWords, strings.ToLower(tok))
						}
						if len(thinkWords) > 256 {
							thinkWords = thinkWords[len(thinkWords)-256:]
						}
						thresh := cfg.AgentMode.NudgeRepeatThreshold
						if cfg.V3Part2.LoopBreaker.Enabled && cfg.V3Part2.LoopBreaker.NgramRepeatThreshold > 0 && cfg.V3Part2.LoopBreaker.NgramRepeatThreshold < thresh {
							thresh = cfg.V3Part2.LoopBreaker.NgramRepeatThreshold
						}
						looped := detectNgramLoop(thinkWords, cfg.AgentMode.NudgeNgramSize, thresh)
						if (looped || s.nudgeFlag.Swap(false)) && (strings.Contains(deltaTxt, "\n") || strings.Contains(deltaTxt, ".")) {
							_, _ = io.WriteString(w, line+"\n")
							if flusher != nil {
								flusher.Flush()
							}
							needNudge = true
							break
						}
					}
					_, _ = io.WriteString(w, line+"\n")
					if flusher != nil {
						flusher.Flush()
					}
				} else if trimmed != "" {
					_, _ = io.WriteString(w, line)
				}
			}
			if rErr != nil {
				break
			}
		}
		resp.Body.Close()
		if !needNudge {
			break
		}
		nudged = true
		s.nudgeCount.Add(1)
	}
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
	return nudged
}

func extractSSEDelta(jsonChunk string) (string, bool) {
	var m struct {
		Choices []struct {
			Delta struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal([]byte(jsonChunk), &m) != nil || len(m.Choices) == 0 {
		return "", false
	}
	if m.Choices[0].Delta.ReasoningContent != "" {
		return m.Choices[0].Delta.ReasoningContent, true
	}
	return m.Choices[0].Delta.Content, false
}

func detectNgramLoop(words []string, n, threshold int) bool {
	if n <= 1 || len(words) < n*threshold {
		return false
	}
	counts := make(map[string]int)
	for i := 0; i <= len(words)-n; i++ {
		key := strings.Join(words[i:i+n], " ")
		counts[key]++
		if counts[key] >= threshold {
			return true
		}
	}
	return false
}

func emitSSEDelta(w http.ResponseWriter, flusher http.Flusher, model, text string) {
	chunk := map[string]interface{}{
		"object": "chat.completion.chunk",
		"model":  model,
		"choices": []map[string]interface{}{
			{"index": 0, "delta": map[string]interface{}{"content": text}},
		},
	}
	raw, _ := json.Marshal(chunk)
	_, _ = io.WriteString(w, "data: "+string(raw)+"\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *ProxyServer) writeShortCircuitResponse(w http.ResponseWriter, parsed ChatRequest, text string) {
	if parsed.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		emitSSEDelta(w, flusher, parsed.Model, text)
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		return
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"id":     "paged-proxy-local",
		"object": "chat.completion",
		"model":  parsed.Model,
		"choices": []map[string]interface{}{
			{"index": 0, "finish_reason": "stop", "message": map[string]interface{}{"role": "assistant", "content": text}},
		},
	})
}

func (s *ProxyServer) forwardRaw(w http.ResponseWriter, r *http.Request, backend string, body []byte) {
	target, err := url.Parse(backend)
	if err != nil {
		http.Error(w, "invalid backend URL", http.StatusInternalServerError)
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	httputil.NewSingleHostReverseProxy(target).ServeHTTP(w, r)
}

func writeJSON(w http.ResponseWriter, code int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}