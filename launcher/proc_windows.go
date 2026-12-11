//go:build windows

package main

import (
	"os/exec"
	"syscall"
	"time"
)

const (
	createNewProcessGroup = 0x00000200
	ctrlBreakEvent        = 1
	ctrlCloseEvent        = 2
)

var (
	kernel32                  = syscall.NewLazyDLL("kernel32.dll")
	procGenerateConsoleCtrl   = kernel32.NewProc("GenerateConsoleCtrlEvent")
	procSetConsoleCtrlHandler = kernel32.NewProc("SetConsoleCtrlHandler")
	closeHandler              func()
)

func prepareChild(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: createNewProcessGroup}
}

// interruptChild sends CTRL_BREAK to the backend's process group; Python handles it
// (SIGBREAK) and stops the Bedrock server gracefully.
func interruptChild(cmd *exec.Cmd) {
	if cmd.Process != nil {
		procGenerateConsoleCtrl.Call(ctrlBreakEvent, uintptr(cmd.Process.Pid))
	}
}

// onConsoleClose runs fn when the console window is closed; Windows gives the process a few
// seconds, so we block the handler while the shutdown runs.
func onConsoleClose(fn func()) {
	closeHandler = fn
	cb := syscall.NewCallback(func(ctrl uintptr) uintptr {
		if ctrl == ctrlCloseEvent && closeHandler != nil {
			closeHandler()
			time.Sleep(20 * time.Second)
			return 1
		}
		return 0
	})
	procSetConsoleCtrlHandler.Call(cb, 1)
}
