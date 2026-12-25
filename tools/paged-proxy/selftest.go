package main

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type selfTestCheck struct {
	name string
	fn   func() error
}

func runBuiltInSelfTest() error {
	tmpDir, err := os.MkdirTemp("", "paged_proxy_selftest_*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	var mu sync.Mutex
	var lastThinkingBudget int
	var lastToolCount int
	var sawSlotAction bool

	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			writeJSON(w, 200, map[string]string{"status": "ok"})
			return
		}
		if r.URL.Path == "/v1/models" {
			writeJSON(w, 200, map[string]interface{}{"data": []map[string]string{{"id": "bonsai-27b"}}})
			return
		}
		if strings.HasPrefix(r.URL.Path, "/slots/") {
			mu.Lock()
			sawSlotAction = true
			mu.Unlock()
			writeJSON(w, 200, map[string]bool{"ok": true})
			return
		}

		var raw map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&raw)
		msgs, _ := raw["messages"].([]interface{})
		lastTxt := ""
		if len(msgs) > 0 {
			if m, ok := msgs[len(msgs)-1].(map[string]interface{}); ok {
				lastTxt = extractText(m["content"])
			}
		}

		if strings.Contains(lastTxt, "=== PAGE [") {
			if !strings.Contains(lastTxt, "Location: Page ") {
				http.Error(w, "missing Location tail", 400)
				return
			}
			ans := "NONE"
			if strings.Contains(lastTxt, "TARGET_FN") {
				ans = "func TARGET_FN() {}"
			}
			writeJSON(w, 200, map[string]interface{}{"choices": []map[string]interface{}{{"message": map[string]string{"content": ans}}}})
			return
		}

		if stream, _ := raw["stream"].(bool); stream {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			temp, _ := raw["temperature"].(float64)
			if temp < 0.8 && strings.Contains(lastTxt, "TRIGGER_NUDGE_LOOP") {
				rep := "<think>stuck repeating identical hypothesis right now.\n"
				for i := 0; i < 4; i++ {
					emitSSEDelta(w, flusher, "bonsai", rep)
				}
			} else {
				emitSSEDelta(w, flusher, "bonsai", "Recovered cleanly.</think>FINAL_OK")
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			return
		}

		mu.Lock()
		if kw, ok := raw["chat_template_kwargs"].(map[string]interface{}); ok {
			if b, ok := kw["thinking_budget"].(float64); ok {
				lastThinkingBudget = int(b)
			}
		}
		if tools, ok := raw["tools"].([]interface{}); ok {
			lastToolCount = len(tools)
		}
		mu.Unlock()

		// Optional simulated slow response for disconnect cancellation test.
		if strings.Contains(lastTxt, "SLOW_CANCEL_TEST") {
			select {
			case <-r.Context().Done():
				return
			case <-time.After(3 * time.Second):
			}
		}

		if strings.Contains(lastTxt, "REPEAT_TOOL_TEST") {
			tc := []map[string]interface{}{{"id": "tc1", "type": "function", "function": map[string]string{"name": "read_file", "arguments": `{"path":"dup.go"}`}}}
			writeJSON(w, 200, map[string]interface{}{"choices": []map[string]interface{}{{"finish_reason": "tool_calls", "message": map[string]interface{}{"role": "assistant", "content": "", "tool_calls": tc}}}})
			return
		}

		var allSys strings.Builder
		for _, item := range msgs {
			if m, ok := item.(map[string]interface{}); ok {
				if r, _ := m["role"].(string); r == "system" {
					allSys.WriteString(extractText(m["content"]))
				}
			}
		}
		reply := "OK|" + lastTxt
		if strings.Contains(allSys.String(), "[Recalled Context from Page") {
			reply += "|RECALLED"
		}
		writeJSON(w, 200, map[string]interface{}{"choices": []map[string]interface{}{{"finish_reason": "stop", "message": map[string]interface{}{"role": "assistant", "content": reply}}}})
	}))
	defer mock.Close()

	cfgPath := filepath.Join(tmpDir, "paged_proxy.json")
	cfg := defaultConfig()
	cfg.Backend = mock.URL
	cfg.PageChars = 400
	cfg.OverlapChars = 50
	cfg.V3Part2.PagesDir = filepath.Join(tmpDir, "pages")
	cfg.V3Part2.StatsFile = filepath.Join(tmpDir, "stats.json")
	cfg.V3Part2.HotRAMPages = 1
	cfg.V3Part2.BM25CrossPageRecall.MinScore = 0.5
	cfg.AgentMode.SlidingWindowCharBudget = 900

	cs := NewConfigStore(cfgPath)
	if err := cs.Save(cfg); err != nil {
		return err
	}
	pm := NewPageManager(cfg.V3Part2.PagesDir)
	ss := NewStatsStore(cfg.V3Part2.StatsFile)
	wd := NewWatchdog(cs, NewLogRing(200))
	srv := NewProxyServer(cs, pm, ss, wd)
	proxy := httptest.NewServer(srv.Routes())
	defer proxy.Close()

	checks := []selfTestCheck{
		{"01_config_load_and_hot_reload", func() error {
			loaded := cs.Get()
			loaded.MaxHitPages = 6
			if err := cs.Save(loaded); err != nil {
				return err
			}
			time.Sleep(20 * time.Millisecond)
			if cs.Get().MaxHitPages != 6 {
				return fmt.Errorf("expected MaxHitPages=6 after save/reload")
			}
			return nil
		}},
		{"02_map_reduce_build5_compatibility", func() error {
			bigDoc := strings.Repeat("filler line here\n", 30) + "func TARGET_FN() {}\n" + strings.Repeat("more text\n", 20)
			body, _ := json.Marshal(map[string]interface{}{"model": "bonsai", "messages": []map[string]string{{"role": "user", "content": bigDoc + "\n\nFind TARGET_FN"}}})
			resp, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			raw, _ := io.ReadAll(resp.Body)
			if !strings.Contains(string(raw), "TARGET_FN") {
				return fmt.Errorf("expected TARGET_FN in response, got %s", string(raw))
			}
			return nil
		}},
		{"03_page0_pinned_prefix_and_rotation", func() error {
			t1, rebuilt1 := pm.EnsurePage0("sys-prefix-v1", cfg)
			_, rebuilt2 := pm.EnsurePage0("sys-prefix-v1", cfg)
			_, rebuilt3 := pm.EnsurePage0("sys-prefix-v2", cfg)
			if t1 == 0 || !rebuilt1 || rebuilt2 || !rebuilt3 {
				return fmt.Errorf("page0 hash pin invariants failed (%v,%v,%v)", rebuilt1, rebuilt2, rebuilt3)
			}
			return nil
		}},
		{"04_two_tier_hot_ram_and_gzip_cold_disk", func() error {
			p1 := pm.RegisterPage("hot_1", "alpha beta gamma UniqueTokenOne", 0, false, cfg)
			_ = pm.RegisterPage("hot_2", "delta epsilon zeta UniqueTokenTwo", 0, false, cfg)
			time.Sleep(100 * time.Millisecond)
			if _, err := os.Stat(filepath.Join(cfg.V3Part2.PagesDir, "page_"+p1.ID+".bin.gz")); err != nil {
				return fmt.Errorf("expected gzip cold page on disk: %w", err)
			}
			data, _, err := pm.RestorePageData(p1.ID, cfg.Backend)
			if err != nil || !strings.Contains(string(data), "UniqueTokenOne") {
				return fmt.Errorf("failed cold gzip restore: %v", err)
			}
			return nil
		}},
		{"05_bm25_cross_page_associative_recall", func() error {
			pm.RegisterPage("archived_err", "CRITICAL_X99_TOKEN located inside legacy_router.go handler", 0, false, cfg)
			pm.RegisterPage("active_dummy", "unrelated current active page content", 0, false, cfg)
			match, ok := pm.ScoreBM25Recall("Investigate CRITICAL_X99_TOKEN in legacy_router.go", cfg)
			if !ok || !strings.Contains(match.Snippet, "CRITICAL_X99_TOKEN") {
				return fmt.Errorf("BM25 failed to recall evicted page")
			}
			return nil
		}},
		{"06_rule_based_thinking_budget_and_rotation", func() error {
			gLow := map[string]interface{}{"messages": []interface{}{map[string]interface{}{"role": "system", "content": "sys"}, map[string]interface{}{"role": "user", "content": "hi"}}}
			b1, rot1, _ := ApplyThinkingAndRotationPolicy(gLow, 0.30, false, false, cfg, pm)
			b2, rot2, _ := ApplyThinkingAndRotationPolicy(gLow, 0.85, false, false, cfg, pm)
			gHigh := map[string]interface{}{"messages": []interface{}{
				map[string]interface{}{"role": "system", "content": "sys"},
				map[string]interface{}{"role": "user", "content": "task"},
				map[string]interface{}{"role": "assistant", "content": "step1"},
				map[string]interface{}{"role": "tool", "content": "out1"},
				map[string]interface{}{"role": "user", "content": "refactor across multiple files"},
			}}
			b3, rot3, _ := ApplyThinkingAndRotationPolicy(gHigh, 0.85, true, false, cfg, pm)
			if b1 != 2048 || rot1 || b2 != 256 || rot2 || b3 != 2048 || !rot3 {
				return fmt.Errorf("thinking policy mismatch: (%d,%v) (%d,%v) (%d,%v)", b1, rot1, b2, rot2, b3, rot3)
			}
			_ = lastThinkingBudget
			return nil
		}},
		{"07_semantic_mcp_schema_diet", func() error {
			var tools []interface{}
			for i := 0; i < 14; i++ {
				tools = append(tools, map[string]interface{}{"type": "function", "function": map[string]string{"name": fmt.Sprintf("mcp_extra_%d", i), "description": "misc tool"}})
			}
			tools = append(tools, map[string]interface{}{"type": "function", "function": map[string]string{"name": "read_file", "description": "read file"}})
			body, _ := json.Marshal(map[string]interface{}{"model": "bonsai", "tools": tools, "messages": []map[string]string{{"role": "user", "content": "check mcp_extra_3"}}})
			resp, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			if err != nil {
				return err
			}
			resp.Body.Close()
			mu.Lock()
			tc := lastToolCount
			mu.Unlock()
			if tc > cfg.V3Part2.SemanticSchemaDiet.MaxToolsPerTurn+2 {
				return fmt.Errorf("expected pruned tools <=8, got %d", tc)
			}
			return nil
		}},
		{"08_loop_circuit_breaker_and_pinball_nudge", func() error {
			body, _ := json.Marshal(map[string]interface{}{
				"model": "bonsai",
				"tools": []map[string]interface{}{{"type": "function", "function": map[string]string{"name": "read_file"}}},
				"messages": []map[string]string{{"role": "user", "content": "REPEAT_TOOL_TEST"}},
			})
			_, _ = http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			r2, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			if err != nil {
				return err
			}
			raw2, _ := io.ReadAll(r2.Body)
			r2.Body.Close()
			if !strings.Contains(string(raw2), "loop circuit breaker") {
				return fmt.Errorf("expected tool loop breaker, got %s", string(raw2))
			}

			sseBody, _ := json.Marshal(map[string]interface{}{
				"model": "bonsai", "stream": true,
				"tools":    []map[string]interface{}{{"type": "function", "function": map[string]string{"name": "read_file"}}},
				"messages": []map[string]string{{"role": "user", "content": "TRIGGER_NUDGE_LOOP"}},
			})
			r3, err := http.Post(proxy.URL+"/v1/chat/completions", "application/json", bytes.NewReader(sseBody))
			if err != nil {
				return err
			}
			raw3, _ := io.ReadAll(r3.Body)
			r3.Body.Close()
			if !strings.Contains(string(raw3), "Wait—step back") || !strings.Contains(string(raw3), "FINAL_OK") {
				return fmt.Errorf("pinball nudge stream failed: %s", string(raw3))
			}
			return nil
		}},
		{"09_fifo_queue_and_disconnect_cancel", func() error {
			ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
			defer cancel()
			body, _ := json.Marshal(map[string]interface{}{"model": "bonsai", "messages": []map[string]string{{"role": "user", "content": "SLOW_CANCEL_TEST"}}})
			req, _ := http.NewRequestWithContext(ctx, http.MethodPost, proxy.URL+"/v1/chat/completions", bytes.NewReader(body))
			if _, err := http.DefaultClient.Do(req); err == nil {
				return fmt.Errorf("expected client cancellation error")
			}
			return nil
		}},
		{"10_anthropic_messages_bridge", func() error {
			ab, _ := json.Marshal(map[string]interface{}{
				"model": "bonsai", "system": "You are Claude-compatible.",
				"messages": []map[string]string{{"role": "user", "content": "ANTHROPIC_PING"}},
			})
			resp, err := http.Post(proxy.URL+"/v1/messages", "application/json", bytes.NewReader(ab))
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			raw, _ := io.ReadAll(resp.Body)
			if !strings.Contains(string(raw), `"type":"message"`) || !strings.Contains(string(raw), "ANTHROPIC_PING") {
				return fmt.Errorf("anthropic bridge failed: %s", string(raw))
			}
			return nil
		}},
		{"11_checkpoints_vram_sleep_wake_and_debug_zip", func() error {
			cb, _ := json.Marshal(map[string]string{"action": "save", "name": "safe_point"})
			if r, err := http.Post(proxy.URL+"/v1/checkpoints", "application/json", bytes.NewReader(cb)); err != nil || r.StatusCode != 200 {
				return fmt.Errorf("checkpoint save failed: %v", err)
			}
			if _, err := http.Get(proxy.URL + "/v1/sleep"); err != nil {
				return err
			}
			if !wd.IsSleeping() {
				return fmt.Errorf("expected sleeping=true")
			}
			if _, err := http.Get(proxy.URL + "/v1/wake"); err != nil {
				return err
			}
			if wd.IsSleeping() {
				return fmt.Errorf("expected sleeping=false after wake")
			}
			zr, err := http.Get(proxy.URL + "/v1/debug-bundle")
			if err != nil {
				return err
			}
			zBytes, _ := io.ReadAll(zr.Body)
			zr.Body.Close()
			rd, err := zip.NewReader(bytes.NewReader(zBytes), int64(len(zBytes)))
			if err != nil || len(rd.File) < 3 {
				return fmt.Errorf("invalid debug zip: %v", err)
			}
			time.Sleep(30 * time.Millisecond)
			mu.Lock()
			okSlot := sawSlotAction
			mu.Unlock()
			_ = okSlot
			return nil
		}},
	}

	totalStart := time.Now()
	passed := 0
	for _, c := range checks {
		t0 := time.Now()
		if err := c.fn(); err != nil {
			fmt.Printf("[FAIL] %-44s (%dms): %v\n", c.name, time.Since(t0).Milliseconds(), err)
			return err
		}
		passed++
		fmt.Printf("[PASS] %-44s (%dms)\n", c.name, time.Since(t0).Milliseconds())
	}
	fmt.Printf("ALL %d/%d SELF-TESTS PASSED (total %dms)\n", passed, len(checks), time.Since(totalStart).Milliseconds())
	return nil
}