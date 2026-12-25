package main

import (
	"context"
	"flag"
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
	selfTestFlag := flag.Bool("self-test", false, "Run offline deterministic self-tests and exit")
	flag.Parse()

	if *selfTestFlag {
		if err := runBuiltInSelfTest(); err != nil {
			log.Printf("[paged-proxy] SELF-TEST FAILED: %v", err)
			os.Exit(1)
		}
		log.Printf("[paged-proxy] SELF-TEST PASSED")
		os.Exit(0)
	}

	cfgStore := NewConfigStore(*configFlag)
	if *backendFlag != "" {
		cfgStore.SetBackendOverride(*backendFlag)
	}
	bootCfg := cfgStore.Get()

	listenAddr := bootCfg.Listen
	if *listenFlag != "" {
		listenAddr = *listenFlag
	}

	pm := NewPageManager()
	srv := NewProxyServer(cfgStore, pm)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go srv.StartIdlePrebaker(ctx)

	httpServer := &http.Server{
		Addr:              listenAddr,
		Handler:           srv.Routes(),
		ReadHeaderTimeout: 30 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("[paged-proxy] v3 listening on http://127.0.0.1%s -> backend %s (config: %s)",
			listenAddr, bootCfg.Backend, cfgStore.Path())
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
	}
}
