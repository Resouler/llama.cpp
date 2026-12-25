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

type BM25RecallConfig struct {
	Enabled            bool    `json:"enabled"`
	MaxInjectedTokens  int     `json:"max_injected_tokens"`
	MinScore           float64 `json:"min_score"`
	AutoSwapOnHighMatch bool   `json:"auto_swap_on_high_match"`
}

type ThinkingPolicyConfig struct {
	Mode                       string  `json:"mode"`
	LowFillThreshold           float64 `json:"low_fill_threshold"`
	HighFillThinkingCap        int     `json:"high_fill_thinking_cap"`
	NormalThinkingBudget       int     `json:"normal_thinking_budget"`
	RotatePageOnComplexHighFill bool   `json:"rotate_page_on_complex_high_fill"`
}

type SchemaDietConfig struct {
	Enabled         bool     `json:"enabled"`
	MaxToolsPerTurn int      `json:"max_tools_per_turn"`
	AlwaysKeepTools []string `json:"always_keep_tools"`
}

type LoopBreakerConfig struct {
	Enabled               bool `json:"enabled"`
	MaxIdenticalToolCalls int  `json:"max_identical_tool_calls"`
	NgramRepeatThreshold  int  `json:"ngram_repeat_threshold"`
}

type V3Part2Config struct {
	PinnedPage0          bool                 `json:"pinned_page0"`
	HotRAMPages          int                  `json:"hot_ram_pages"`
	ColdDiskCompress     bool                 `json:"cold_disk_zstd"`
	PagesDir             string               `json:"pages_dir"`
	StatsFile            string               `json:"stats_file"`
	PassthroughMode      bool                 `json:"passthrough_mode"`
	ServerExe            string               `json:"server_exe"`
	ServerArgs           []string             `json:"server_args"`
	IdleVRAMSleepMinutes int                  `json:"idle_vram_sleep_minutes"`
	BM25CrossPageRecall  BM25RecallConfig     `json:"bm25_cross_page_recall"`
	ThinkingPolicy       ThinkingPolicyConfig `json:"thinking_policy"`
	SemanticSchemaDiet   SchemaDietConfig     `json:"semantic_schema_diet"`
	LoopBreaker          LoopBreakerConfig    `json:"loop_breaker"`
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
	V3Part2               V3Part2Config   `json:"v3_part2"`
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
		AttentionWindowTokens: 16384,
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
		V3Part2: V3Part2Config{
			PinnedPage0:          true,
			HotRAMPages:          2,
			ColdDiskCompress:     true,
			PagesDir:             "pages",
			StatsFile:            "stats.json",
			PassthroughMode:      false,
			IdleVRAMSleepMinutes: 15,
			BM25CrossPageRecall: BM25RecallConfig{
				Enabled:           true,
				MaxInjectedTokens: 300,
				MinScore:          2.5,
			},
			ThinkingPolicy: ThinkingPolicyConfig{
				Mode:                        "rule_based",
				LowFillThreshold:            0.75,
				HighFillThinkingCap:         256,
				NormalThinkingBudget:        2048,
				RotatePageOnComplexHighFill: true,
			},
			SemanticSchemaDiet: SchemaDietConfig{
				Enabled:         true,
				MaxToolsPerTurn: 6,
				AlwaysKeepTools: []string{"read_file", "write_to_file", "replace_in_file", "execute_command", "paged_scan_file"},
			},
			LoopBreaker: LoopBreakerConfig{
				Enabled:               true,
				MaxIdenticalToolCalls: 2,
				NgramRepeatThreshold:  4,
			},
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
	if cfg.V3Part2.HotRAMPages <= 0 {
		cfg.V3Part2.HotRAMPages = def.V3Part2.HotRAMPages
	}
	if strings.TrimSpace(cfg.V3Part2.PagesDir) == "" {
		cfg.V3Part2.PagesDir = def.V3Part2.PagesDir
	}
	if strings.TrimSpace(cfg.V3Part2.StatsFile) == "" {
		cfg.V3Part2.StatsFile = def.V3Part2.StatsFile
	}
	if cfg.V3Part2.BM25CrossPageRecall.MaxInjectedTokens <= 0 {
		cfg.V3Part2.BM25CrossPageRecall.MaxInjectedTokens = def.V3Part2.BM25CrossPageRecall.MaxInjectedTokens
	}
	if cfg.V3Part2.ThinkingPolicy.LowFillThreshold <= 0 || cfg.V3Part2.ThinkingPolicy.LowFillThreshold >= 1 {
		cfg.V3Part2.ThinkingPolicy.LowFillThreshold = def.V3Part2.ThinkingPolicy.LowFillThreshold
	}
	if cfg.V3Part2.ThinkingPolicy.HighFillThinkingCap <= 0 {
		cfg.V3Part2.ThinkingPolicy.HighFillThinkingCap = def.V3Part2.ThinkingPolicy.HighFillThinkingCap
	}
	if cfg.V3Part2.ThinkingPolicy.NormalThinkingBudget <= 0 {
		cfg.V3Part2.ThinkingPolicy.NormalThinkingBudget = def.V3Part2.ThinkingPolicy.NormalThinkingBudget
	}
	if cfg.V3Part2.SemanticSchemaDiet.MaxToolsPerTurn <= 0 {
		cfg.V3Part2.SemanticSchemaDiet.MaxToolsPerTurn = def.V3Part2.SemanticSchemaDiet.MaxToolsPerTurn
	}
	if cfg.V3Part2.LoopBreaker.MaxIdenticalToolCalls <= 0 {
		cfg.V3Part2.LoopBreaker.MaxIdenticalToolCalls = def.V3Part2.LoopBreaker.MaxIdenticalToolCalls
	}
	if cfg.V3Part2.LoopBreaker.NgramRepeatThreshold <= 1 {
		cfg.V3Part2.LoopBreaker.NgramRepeatThreshold = def.V3Part2.LoopBreaker.NgramRepeatThreshold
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

type LifetimeStats struct {
	TokensServed       uint64  `json:"tokens_served"`
	PrefillSecSaved    float64 `json:"prefill_sec_saved"`
	TotalGenTokens     uint64  `json:"total_gen_tokens"`
	TotalGenSeconds    float64 `json:"total_gen_seconds"`
	AvgTokPerSec       float64 `json:"avg_tok_per_sec"`
	PageRotations      uint64  `json:"page_rotations"`
	SchemaTokensPruned uint64  `json:"schema_tokens_pruned"`
	BM25Recalls        uint64  `json:"bm25_recalls"`
	LoopBreaks         uint64  `json:"loop_breaks"`
}

type StatsStore struct {
	mu    sync.Mutex
	path  string
	stats LifetimeStats
}

func NewStatsStore(path string) *StatsStore {
	if strings.TrimSpace(path) == "" {
		path = "stats.json"
	}
	ss := &StatsStore{path: path}
	if data, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(data, &ss.stats)
	}
	return ss
}

func (ss *StatsStore) Record(tokens uint64, prefillSavedSec float64, genToks uint64, genSec float64, prunedSchema uint64, recalled bool, rotated bool, loopBroke bool) {
	ss.mu.Lock()
	defer ss.mu.Unlock()
	ss.stats.TokensServed += tokens
	ss.stats.PrefillSecSaved += prefillSavedSec
	ss.stats.TotalGenTokens += genToks
	ss.stats.TotalGenSeconds += genSec
	if ss.stats.TotalGenSeconds > 0 {
		ss.stats.AvgTokPerSec = float64(ss.stats.TotalGenTokens) / ss.stats.TotalGenSeconds
	}
	ss.stats.SchemaTokensPruned += prunedSchema
	if recalled {
		ss.stats.BM25Recalls++
	}
	if rotated {
		ss.stats.PageRotations++
	}
	if loopBroke {
		ss.stats.LoopBreaks++
	}
	if raw, err := json.MarshalIndent(ss.stats, "", "  "); err == nil {
		_ = os.WriteFile(ss.path, raw, 0644)
	}
}

func (ss *StatsStore) Get() LifetimeStats {
	ss.mu.Lock()
	defer ss.mu.Unlock()
	return ss.stats
}