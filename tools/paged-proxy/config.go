package main

import (
	"encoding/json"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type AgentModeConfig struct {
	Enabled                 bool   `json:"enabled"`
	ExposePagedScanTool     bool   `json:"expose_paged_scan_tool"`
	SlidingWindowCharBudget int    `json:"sliding_window_char_budget"`
	ToolOutputMaxChars      int    `json:"tool_output_max_chars"`
	WorkspaceMapMaxChars    int    `json:"workspace_map_max_chars"`
	RoutineThinkBudget      int    `json:"routine_think_budget"`
	DebugThinkBudget        int    `json:"debug_think_budget"`
	NudgeOnLoop             bool   `json:"nudge_on_loop"`
	NudgeNgramSize          int    `json:"nudge_ngram_size"`
	NudgeRepeatThreshold    int    `json:"nudge_repeat_threshold"`
	VerifyCmd               string `json:"verify_cmd"`
	MaxSelfHealRetries      int    `json:"max_self_heal_retries"`
}

type OracleConfig struct {
	Enabled          bool   `json:"enabled"`
	APIKeyEnv        string `json:"api_key_env"`
	Endpoint         string `json:"endpoint"`
	Model            string `json:"model"`
	DailyLimit       int    `json:"daily_limit"`
	MinLogicFailures int    `json:"min_logic_failures"`
	QuotaFile        string `json:"quota_file"`
	LessonsFile      string `json:"lessons_file"`
	MaxLessonsChars  int    `json:"max_lessons_chars"`
	DatasetFile      string `json:"dataset_file"`
}

type ProxyConfig struct {
	Listen                string          `json:"listen"`
	Backend               string          `json:"backend"`
	Backends              []string        `json:"backends"`
	PageChars             int             `json:"page_chars"`
	OverlapChars          int             `json:"overlap_chars"`
	MaxHitPages           int             `json:"max_hit_pages"`
	MaxPinnedChars        int             `json:"max_pinned_chars"`
	MaxMergeChars         int             `json:"max_merge_chars"`
	PageMaxTokens         int             `json:"page_max_tokens"`
	MaxTokens             int             `json:"max_tokens"`
	DisablePageThink      bool            `json:"disable_page_thinking"`
	Temperature           float64         `json:"temperature"`
	TimeoutSeconds        int             `json:"timeout_seconds"`
	PagePromptPrefix      string          `json:"page_prompt_prefix"`
	MergePromptPrefix     string          `json:"merge_prompt_prefix"`
	MaxVirtualTokens      int             `json:"max_virtual_tokens"`
	AttentionWindowTokens int             `json:"attention_window_tokens"`
	AttentionSinksTokens  int             `json:"attention_sinks_tokens"`
	MaxFullWriteLines     int             `json:"max_full_write_lines"`
	IdlePrebakeSeconds    int             `json:"idle_prebake_seconds"`
	SupportURL            string          `json:"support_url"`
	DashboardFile         string          `json:"dashboard_file"`
	AgentMode             AgentModeConfig `json:"agent_mode"`
	SimulacrumOracle      OracleConfig    `json:"simulacrum_oracle"`
}

func defaultConfig() ProxyConfig {
	return ProxyConfig{
		Listen:           ":8081",
		Backend:          "http://127.0.0.1:1234",
		Backends:         []string{},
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
		MergePromptPrefix:     "Verbatim extracts found across the document (reproduce exact code/text faithfully without omitting lines):",
		MaxVirtualTokens:      262144,
		AttentionWindowTokens: 8192,
		AttentionSinksTokens:  2048,
		MaxFullWriteLines:     150,
		IdlePrebakeSeconds:    15,
		SupportURL:            "https://resouler.github.io",
		DashboardFile:         "",
		AgentMode: AgentModeConfig{
			Enabled:                 true,
			ExposePagedScanTool:     true,
			SlidingWindowCharBudget: 16500,
			ToolOutputMaxChars:      4500,
			WorkspaceMapMaxChars:    1200,
			RoutineThinkBudget:      1536,
			DebugThinkBudget:        4096,
			NudgeOnLoop:             true,
			NudgeNgramSize:          8,
			NudgeRepeatThreshold:    3,
			VerifyCmd:               "",
			MaxSelfHealRetries:      2,
		},
		SimulacrumOracle: OracleConfig{
			Enabled:          false,
			APIKeyEnv:        "GEMINI_API_KEY",
			Endpoint:         "https://googleapis.com",
			Model:            "gemini-4-hydrogen",
			DailyLimit:       20,
			MinLogicFailures: 2,
			QuotaFile:        "simulacrum_quota.json",
			LessonsFile:      "LESSONS.md",
			MaxLessonsChars:  2400,
			DatasetFile:      "rsi_dataset.jsonl",
		},
	}
}

func normalizeConfig(cfg ProxyConfig) ProxyConfig {
	def := defaultConfig()
	if strings.TrimSpace(cfg.Listen) == "" {
		cfg.Listen = def.Listen
	}
	if strings.TrimSpace(cfg.Backend) == "" {
		cfg.Backend = def.Backend
	}
	cfg.Backend = strings.TrimRight(cfg.Backend, "/")
	if cfg.PageChars <= 0 {
		cfg.PageChars = def.PageChars
	}
	if cfg.OverlapChars < 0 {
		cfg.OverlapChars = 0
	}
	if cfg.OverlapChars >= cfg.PageChars {
		cfg.OverlapChars = cfg.PageChars / 10
	}
	if cfg.MaxHitPages < 0 {
		cfg.MaxHitPages = def.MaxHitPages
	}
	if cfg.MaxPinnedChars <= 0 {
		cfg.MaxPinnedChars = def.MaxPinnedChars
	}
	if cfg.MaxMergeChars <= 0 {
		cfg.MaxMergeChars = def.MaxMergeChars
	}
	if cfg.PageMaxTokens == 0 {
		cfg.PageMaxTokens = def.PageMaxTokens
	}
	if cfg.MaxTokens == 0 {
		cfg.MaxTokens = def.MaxTokens
	}
	if cfg.TimeoutSeconds <= 0 {
		cfg.TimeoutSeconds = def.TimeoutSeconds
	}
	if strings.TrimSpace(cfg.PagePromptPrefix) == "" {
		cfg.PagePromptPrefix = def.PagePromptPrefix
	}
	if strings.TrimSpace(cfg.MergePromptPrefix) == "" {
		cfg.MergePromptPrefix = def.MergePromptPrefix
	}
	if cfg.MaxVirtualTokens <= 0 {
		cfg.MaxVirtualTokens = def.MaxVirtualTokens
	}
	if cfg.AttentionWindowTokens <= 0 {
		cfg.AttentionWindowTokens = def.AttentionWindowTokens
	}
	if cfg.AttentionSinksTokens <= 0 {
		cfg.AttentionSinksTokens = def.AttentionSinksTokens
	}
	if cfg.MaxFullWriteLines <= 0 {
		cfg.MaxFullWriteLines = def.MaxFullWriteLines
	}
	if cfg.IdlePrebakeSeconds <= 0 {
		cfg.IdlePrebakeSeconds = def.IdlePrebakeSeconds
	}
	if strings.TrimSpace(cfg.SupportURL) == "" {
		cfg.SupportURL = def.SupportURL
	}
	if cfg.AgentMode.SlidingWindowCharBudget <= 0 {
		cfg.AgentMode.SlidingWindowCharBudget = def.AgentMode.SlidingWindowCharBudget
	}
	if cfg.AgentMode.ToolOutputMaxChars <= 0 {
		cfg.AgentMode.ToolOutputMaxChars = def.AgentMode.ToolOutputMaxChars
	}
	if cfg.AgentMode.WorkspaceMapMaxChars <= 0 {
		cfg.AgentMode.WorkspaceMapMaxChars = def.AgentMode.WorkspaceMapMaxChars
	}
	if cfg.AgentMode.RoutineThinkBudget <= 0 {
		cfg.AgentMode.RoutineThinkBudget = def.AgentMode.RoutineThinkBudget
	}
	if cfg.AgentMode.DebugThinkBudget <= 0 {
		cfg.AgentMode.DebugThinkBudget = def.AgentMode.DebugThinkBudget
	}
	if cfg.AgentMode.NudgeNgramSize <= 1 {
		cfg.AgentMode.NudgeNgramSize = def.AgentMode.NudgeNgramSize
	}
	if cfg.AgentMode.NudgeRepeatThreshold <= 1 {
		cfg.AgentMode.NudgeRepeatThreshold = def.AgentMode.NudgeRepeatThreshold
	}
	if cfg.AgentMode.MaxSelfHealRetries <= 0 {
		cfg.AgentMode.MaxSelfHealRetries = def.AgentMode.MaxSelfHealRetries
	}
	if cfg.SimulacrumOracle.DailyLimit <= 0 {
		cfg.SimulacrumOracle.DailyLimit = def.SimulacrumOracle.DailyLimit
	}
	if cfg.SimulacrumOracle.MinLogicFailures <= 0 {
		cfg.SimulacrumOracle.MinLogicFailures = def.SimulacrumOracle.MinLogicFailures
	}
	if strings.TrimSpace(cfg.SimulacrumOracle.QuotaFile) == "" {
		cfg.SimulacrumOracle.QuotaFile = def.SimulacrumOracle.QuotaFile
	}
	if strings.TrimSpace(cfg.SimulacrumOracle.LessonsFile) == "" {
		cfg.SimulacrumOracle.LessonsFile = def.SimulacrumOracle.LessonsFile
	}
	if cfg.SimulacrumOracle.MaxLessonsChars <= 0 {
		cfg.SimulacrumOracle.MaxLessonsChars = def.SimulacrumOracle.MaxLessonsChars
	}
	return cfg
}

func (c ProxyConfig) ActiveBackends() []string {
	var out []string
	seen := make(map[string]bool)
	for _, b := range c.Backends {
		b = strings.TrimRight(strings.TrimSpace(b), "/")
		if b != "" && !seen[b] {
			seen[b] = true
			out = append(out, b)
		}
	}
	if len(out) == 0 && c.Backend != "" {
		out = append(out, strings.TrimRight(c.Backend, "/"))
	}
	return out
}

func resolveDefaultConfigPath() string {
	if _, err := os.Stat("paged_proxy.json"); err == nil {
		return "paged_proxy.json"
	}
	if exe, err := os.Executable(); err == nil {
		return filepath.Join(filepath.Dir(exe), "paged_proxy.json")
	}
	return "paged_proxy.json"
}

type ConfigStore struct {
	mu              sync.RWMutex
	path            string
	cfg             ProxyConfig
	lastMod         time.Time
	backendOverride string
}

func NewConfigStore(customPath string) *ConfigStore {
	p := customPath
	if strings.TrimSpace(p) == "" {
		p = resolveDefaultConfigPath()
	}
	cs := &ConfigStore{path: p, cfg: defaultConfig()}
	cs.reloadLocked(true)
	return cs
}

func (cs *ConfigStore) Path() string {
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	return cs.path
}

func (cs *ConfigStore) SetBackendOverride(b string) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cs.backendOverride = strings.TrimRight(strings.TrimSpace(b), "/")
	if cs.backendOverride != "" {
		cs.cfg.Backend = cs.backendOverride
	}
}

func (cs *ConfigStore) Get() ProxyConfig {
	if info, err := os.Stat(cs.path); err == nil {
		cs.mu.RLock()
		unchanged := !info.ModTime().After(cs.lastMod)
		cs.mu.RUnlock()
		if !unchanged {
			cs.mu.Lock()
			cs.reloadLocked(false)
			cs.mu.Unlock()
		}
	}
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	return cs.cfg
}

func (cs *ConfigStore) Save(newCfg ProxyConfig) error {
	norm := normalizeConfig(newCfg)
	raw, err := json.MarshalIndent(norm, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(cs.path, raw, 0644); err != nil {
		return err
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.backendOverride != "" {
		norm.Backend = cs.backendOverride
	}
	cs.cfg = norm
	if info, sErr := os.Stat(cs.path); sErr == nil {
		cs.lastMod = info.ModTime()
	}
	return nil
}

func (cs *ConfigStore) reloadLocked(createIfMissing bool) {
	data, err := os.ReadFile(cs.path)
	if err != nil {
		if os.IsNotExist(err) && createIfMissing {
			if raw, mErr := json.MarshalIndent(cs.cfg, "", "  "); mErr == nil {
				_ = os.WriteFile(cs.path, raw, 0644)
				log.Printf("[paged-proxy] Created default config at %s", cs.path)
			}
		}
		return
	}
	loaded := defaultConfig()
	if uErr := json.Unmarshal(data, &loaded); uErr != nil {
		log.Printf("[paged-proxy] Warning: failed to parse %s (%v); keeping previous config", cs.path, uErr)
		return
	}
	loaded = normalizeConfig(loaded)
	if cs.backendOverride != "" {
		loaded.Backend = cs.backendOverride
	}
	cs.cfg = loaded
	if info, sErr := os.Stat(cs.path); sErr == nil {
		cs.lastMod = info.ModTime()
	}
}