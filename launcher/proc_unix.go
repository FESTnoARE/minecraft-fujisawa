//go:build !windows

package main

import (
	"os/exec"
	"syscall"
)

func prepareChild(cmd *exec.Cmd) {
	// own process group: Ctrl+C in the terminal reaches only us; we forward it once
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

func interruptChild(cmd *exec.Cmd) {
	if cmd.Process != nil {
		cmd.Process.Signal(syscall.SIGINT)
	}
}

func onConsoleClose(fn func()) {} // SIGHUP/SIGTERM are handled through os/signal
