package main

import (
	"context"
	"flag"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

func main() {
	listenFlag := flag.String("listen", "", "Override listen address from paged_proxy.json")
	backendFlag := flag.String("backend", "", "Override backend URL from paged_proxy.json")
	configFlag := flag.String("config", "", "Optional explicit path to paged_proxy.json")
	selfTestFlag := flag.Bool("self-test", false, "Run verbose self-test scorecard and exit")
	flag.Parse()

	if *selfTestFlag {
		if err := runBuiltInSelfTest(); err != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}

	logRing := NewLogRing(200)
	log.SetOutput(io.MultiWriter(os.Stderr, logRing))

	cfgStore := NewConfigStore(*configFlag)
	if *backendFlag != "" {
		cfgStore.SetBackendOverride(*backendFlag)
	}
	bootCfg := cfgStore.Get()

	listenAddr := bootCfg.Listen
	if *listenFlag != "" {
		listenAddr = *listenFlag
	}

	statsStore := NewStatsStore(bootCfg.V3Part2.StatsFile)
	pm := NewPageManager(bootCfg.V3Part2.PagesDir)
	wd := NewWatchdog(cfgStore, logRing)
	srv := NewProxyServer(cfgStore, pm, statsStore, wd)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go srv.StartIdlePrebaker(ctx)
	go wd.StartLoop(ctx)

	httpServer := &http.Server{
		Addr:              listenAddr,
		Handler:           srv.Routes(),
		ReadHeaderTimeout: 30 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("[paged-proxy] v3 (Part 2) listening on http://127.0.0.1%s -> backend %s",
			listenAddr, bootCfg.Backend)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)

	select {
	case err := <-errCh:
		log.Fatalf("[paged-proxy] server error: %v", err)
	case sig := <-sigCh:
		log.Printf("[paged-proxy] received %v; shutting down gracefully...", sig)
		cancel()
		shutCtx, shutCancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer shutCancel()
		if err := httpServer.Shutdown(shutCtx); err != nil {
			log.Printf("[paged-proxy] graceful shutdown error: %v", err)
		}
		wd.StopManagedProcess()
	}
}