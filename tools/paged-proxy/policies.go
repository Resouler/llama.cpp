package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"
	"unicode"
)

type TurnXRay struct {
	PinnedPrefixTokens    int     `json:"pinned_prefix_tokens"`
	RecalledContextTokens int     `json:"recalled_context_tokens"`
	ActiveChatTokens      int     `json:"active_chat_tokens"`
	PrunedSchemaTokens    int     `json:"pruned_schema_tokens"`
	ThinkingCapApplied    int     `json:"thinking_cap_applied"`
	FillRatio             float64 `json:"fill_ratio"`
	RotatedPage           bool    `json:"rotated_page"`
	PolicyRule            string  `json:"policy_rule"`
}

func ApplyThinkingAndRotationPolicy(generic map[string]interface{}, fillRatio float64, isComplex bool, hasRecentErr bool, cfg ProxyConfig, pm *PageManager) (int, bool, string) {
	tp := cfg.V3Part2.ThinkingPolicy
	if strings.ToLower(tp.Mode) != "rule_based" {
		if hasRecentErr {
			return cfg.AgentMode.DebugThinkBudget, false, "legacy_debug"
		}
		return cfg.AgentMode.RoutineThinkBudget, false, "legacy_routine"
	}

	// Rule 1: plenty of headroom (< 0.75) -> full normal thinking budget.
	if fillRatio < tp.LowFillThreshold {
		budget := tp.NormalThinkingBudget
		if hasRecentErr && cfg.AgentMode.DebugThinkBudget > budget {
			budget = cfg.AgentMode.DebugThinkBudget
		}
		return budget, false, "rule1_low_fill_full_budget"
	}

	// Rule 2: high fill (>= 0.75) + complex multi-file / refactor prompt -> rotate to fresh 16k page.
	if isComplex && tp.RotatePageOnComplexHighFill {
		if msgs, ok := generic["messages"].([]interface{}); ok && len(msgs) > 3 {
			var archived strings.Builder
			kept := make([]interface{}, 0, 4)
			for i, item := range msgs {
				m, _ := item.(map[string]interface{})
				role, _ := m["role"].(string)
				if strings.EqualFold(role, "system") || i == 1 || i >= len(msgs)-2 {
					kept = append(kept, item)
				} else {
					archived.WriteString(extractText(m["content"]))
					archived.WriteByte('\n')
				}
			}
			if archived.Len() > 0 {
				pm.RegisterPage("rotated_16k_page", archived.String(), 0, false, cfg)
			}
			handoff := map[string]interface{}{
				"role":    "system",
				"content": "[Page Rotated: Prior turns archived to 262k pool; proceed cleanly with fresh 16k VRAM budget.]",
			}
			generic["messages"] = append([]interface{}{kept[0], handoff}, kept[1:]...)
		}
		return tp.NormalThinkingBudget, true, "rule2_high_fill_rotated_page"
	}

	// Rule 3: high fill (>= 0.75) + short follow-up -> cap thinking & append concise hint.
	if msgs, ok := generic["messages"].([]interface{}); ok && len(msgs) > 0 {
		if m, ok := msgs[0].(map[string]interface{}); ok {
			if role, _ := m["role"].(string); strings.EqualFold(role, "system") {
				cur := extractText(m["content"])
				hint := "\n[Concise Mode: Active 16k page >=75% full; keep reasoning brief and direct.]"
				if !strings.Contains(cur, "[Concise Mode:") {
					m["content"] = cur + hint
				}
			}
		}
	}
	return tp.HighFillThinkingCap, false, "rule3_high_fill_capped"
}

func isComplexPrompt(prompt string) bool {
	lp := strings.ToLower(prompt)
	keywords := []string{"refactor", "across", "multiple files", "architecture", "migrate", "all modules", "redesign", "multi-file"}
	for _, kw := range keywords {
		if strings.Contains(lp, kw) {
			return true
		}
	}
	return len(prompt) > 900
}

func ApplySemanticSchemaDiet(generic map[string]interface{}, cfg ProxyConfig) int {
	diet := cfg.V3Part2.SemanticSchemaDiet
	rawTools, ok := generic["tools"].([]interface{})
	if !ok || !diet.Enabled || len(rawTools) <= diet.MaxToolsPerTurn {
		return 0
	}

	keepSet := make(map[string]bool)
	for _, name := range diet.AlwaysKeepTools {
		keepSet[strings.ToLower(strings.TrimSpace(name))] = true
	}

	// Build context query from latest user + last 2 assistant messages.
	var qBuf strings.Builder
	if msgs, ok := generic["messages"].([]interface{}); ok {
		start := len(msgs) - 4
		if start < 0 {
			start = 0
		}
		for i := start; i < len(msgs); i++ {
			if m, ok := msgs[i].(map[string]interface{}); ok {
				qBuf.WriteString(extractText(m["content"]))
				qBuf.WriteByte(' ')
			}
		}
	}
	qTerms := make(map[string]bool)
	for _, w := range strings.FieldsFunc(strings.ToLower(qBuf.String()), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_'
	}) {
		if len(w) >= 3 {
			qTerms[w] = true
		}
	}

	type scoredTool struct {
		raw   interface{}
		name  string
		keep  bool
		score int
		chars int
	}
	var list []scoredTool
	for _, t := range rawTools {
		rawBytes, _ := json.Marshal(t)
		m, _ := t.(map[string]interface{})
		fn, _ := m["function"].(map[string]interface{})
		name, _ := fn["name"].(string)
		desc, _ := fn["description"].(string)
		always := keepSet[strings.ToLower(name)]
		score := 0
		toolTokens := strings.FieldsFunc(strings.ToLower(name+" "+desc), func(r rune) bool {
			return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_'
		})
		for _, tt := range toolTokens {
			if qTerms[tt] {
				score++
			}
		}
		list = append(list, scoredTool{raw: t, name: name, keep: always, score: score, chars: len(rawBytes)})
	}

	sort.SliceStable(list, func(i, j int) bool {
		if list[i].keep != list[j].keep {
			return list[i].keep
		}
		return list[i].score > list[j].score
	})

	kept := make([]interface{}, 0, diet.MaxToolsPerTurn)
	prunedChars := 0
	for i, item := range list {
		if i < diet.MaxToolsPerTurn || item.keep {
			kept = append(kept, item.raw)
		} else {
			prunedChars += item.chars
		}
	}
	generic["tools"] = kept
	return prunedChars / 3
}

type LoopBreaker struct {
	mu     sync.Mutex
	recent []string
}

func NewLoopBreaker() *LoopBreaker {
	return &LoopBreaker{}
}

func (lb *LoopBreaker) RecordAndCheckToolCall(toolName, argsJSON string, maxIdentical int) (bool, string) {
	if maxIdentical <= 0 {
		maxIdentical = 2
	}
	norm := strings.ToLower(strings.TrimSpace(toolName)) + "|" + strings.Join(strings.Fields(argsJSON), " ")
	sum := sha256.Sum256([]byte(norm))
	h := hex.EncodeToString(sum[:8])

	lb.mu.Lock()
	defer lb.mu.Unlock()
	lb.recent = append(lb.recent, h)
	if len(lb.recent) > 4 {
		lb.recent = lb.recent[len(lb.recent)-4:]
	}
	matches := 0
	for _, x := range lb.recent {
		if x == h {
			matches++
		}
	}
	if matches >= maxIdentical {
		return true, fmt.Sprintf("[paged-proxy loop circuit breaker] Identical tool call '%s' repeated %d times across the last 4 turns. Stop repeating this action and choose a fundamentally different strategy.", toolName, matches)
	}
	return false, ""
}

func (lb *LoopBreaker) Reset() {
	lb.mu.Lock()
	lb.recent = nil
	lb.mu.Unlock()
}