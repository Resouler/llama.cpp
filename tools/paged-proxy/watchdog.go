package main

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type LogRing struct {
	mu    sync.Mutex
	lines []string
	max   int
}

func NewLogRing(maxLines int) *LogRing {
	return &LogRing{max: maxLines}
}

func (lr *LogRing) Write(p []byte) (int, error) {
	lr.mu.Lock()
	defer lr.mu.Unlock()
	for _, ln := range strings.Split(strings.TrimRight(string(p), "\n"), "\n") {
		if ln != "" {
			lr.lines = append(lr.lines, ln)
		}
	}
	if len(lr.lines) > lr.max {
		lr.lines = lr.lines[len(lr.lines)-lr.max:]
	}
	return len(p), nil
}

func (lr *LogRing) Snapshot() []string {
	lr.mu.Lock()
	defer lr.mu.Unlock()
	out := make([]string, len(lr.lines))
	copy(out, lr.lines)
	return out
}

type Watchdog struct {
	cfgStore     *ConfigStore
	logRing      *LogRing
	mu           sync.Mutex
	cmd          *exec.Cmd
	sleeping     atomic.Bool
	restarts     atomic.Uint64
	lastActivity atomic.Int64
}

func NewWatchdog(cs *ConfigStore, lr *LogRing) *Watchdog {
	wd := &Watchdog{cfgStore: cs, logRing: lr}
	wd.lastActivity.Store(time.Now().UnixNano())
	return wd
}

func (wd *Watchdog) TouchActivity() {
	wd.lastActivity.Store(time.Now().UnixNano())
}

func (wd *Watchdog) IsSleeping() bool {
	return wd.sleeping.Load()
}

func (wd *Watchdog) SleepGPU(reason string) {
	wd.mu.Lock()
	defer wd.mu.Unlock()
	wd.sleeping.Store(true)
	if wd.cmd != nil && wd.cmd.Process != nil {
		log.Printf("[watchdog] Sleeping GPU (%s): terminating managed llama-server pid=%d", reason, wd.cmd.Process.Pid)
		_ = wd.cmd.Process.Kill()
		_, _ = wd.cmd.Process.Wait()
		wd.cmd = nil
	} else {
		log.Printf("[watchdog] GPU marked asleep (%s)", reason)
	}
}

func (wd *Watchdog) StopManagedProcess() {
	wd.SleepGPU("shutdown")
}

func (wd *Watchdog) EnsureAwake(ctx context.Context) error {
	wd.TouchActivity()
	if !wd.sleeping.Load() {
		return nil
	}
	cfg := wd.cfgStore.Get()
	wd.mu.Lock()
	defer wd.mu.Unlock()
	wd.sleeping.Store(false)
	if strings.TrimSpace(cfg.V3Part2.ServerExe) == "" {
		log.Printf("[watchdog] Waking proxy state (external llama-server)")
		return nil
	}
	return wd.spawnAndWaitLocked(ctx, cfg)
}

func (wd *Watchdog) spawnAndWaitLocked(ctx context.Context, cfg ProxyConfig) error {
	if wd.cmd != nil && wd.cmd.Process != nil {
		return nil
	}
	cmd := exec.Command(cfg.V3Part2.ServerExe, cfg.V3Part2.ServerArgs...)
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to spawn %s: %w", cfg.V3Part2.ServerExe, err)
	}
	wd.cmd = cmd
	wd.restarts.Add(1)
	log.Printf("[watchdog] Spawned %s pid=%d", cfg.V3Part2.ServerExe, cmd.Process.Pid)

	client := &http.Client{Timeout: 1 * time.Second}
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
		if resp, err := client.Get(cfg.Backend + "/health"); err == nil {
			resp.Body.Close()
			if resp.StatusCode < 500 {
				return nil
			}
		}
		time.Sleep(250 * time.Millisecond)
	}
	return fmt.Errorf("timeout waiting for %s /health", cfg.Backend)
}

func (wd *Watchdog) StartLoop(ctx context.Context) {
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	backoff := 2 * time.Second
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			cfg := wd.cfgStore.Get()
			if wd.sleeping.Load() {
				continue
			}
			idleMin := cfg.V3Part2.IdleVRAMSleepMinutes
			if idleMin > 0 && time.Since(time.Unix(0, wd.lastActivity.Load())) >= time.Duration(idleMin)*time.Minute {
				wd.SleepGPU("idle_timeout")
				continue
			}
			if strings.TrimSpace(cfg.V3Part2.ServerExe) == "" {
				continue
			}
			client := &http.Client{Timeout: 2 * time.Second}
			resp, err := client.Get(cfg.Backend + "/health")
			healthy := err == nil && resp.StatusCode < 500
			if resp != nil {
				resp.Body.Close()
			}
			if !healthy {
				log.Printf("[watchdog] Backend unhealthy; attempting respawn after %v", backoff)
				time.Sleep(backoff)
				wd.mu.Lock()
				wd.cmd = nil
				_ = wd.spawnAndWaitLocked(ctx, cfg)
				wd.mu.Unlock()
				if backoff < 30*time.Second {
					backoff *= 2
				}
			} else {
				backoff = 2 * time.Second
			}
		}
	}
}

func (wd *Watchdog) WriteDebugBundleZip(w io.Writer, statusSnapshot map[string]interface{}) error {
	zw := zip.NewWriter(w)
	defer zw.Close()

	cfg := wd.cfgStore.Get()
	if cfg.SimulacrumOracle.APIKeyEnv != "" {
		cfg.SimulacrumOracle.APIKeyEnv = "[REDACTED]"
	}
	if rawCfg, err := json.MarshalIndent(cfg, "", "  "); err == nil {
		if f, cErr := zw.Create("paged_proxy_redacted.json"); cErr == nil {
			_, _ = f.Write(rawCfg)
		}
	}
	if rawSt, err := json.MarshalIndent(statusSnapshot, "", "  "); err == nil {
		if f, cErr := zw.Create("status.json"); cErr == nil {
			_, _ = f.Write(rawSt)
		}
	}
	gpuOut := []byte("nvidia-smi unavailable")
	if out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu", "--format=csv,noheader").Output(); err == nil && len(bytes.TrimSpace(out)) > 0 {
		gpuOut = out
	}
	if f, cErr := zw.Create("gpu_telemetry.txt"); cErr == nil {
		_, _ = f.Write(gpuOut)
	}
	if f, cErr := zw.Create("logs.txt"); cErr == nil {
		_, _ = io.WriteString(f, strings.Join(wd.logRing.Snapshot(), "\n"))
	}
	return nil
}