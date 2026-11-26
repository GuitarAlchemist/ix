//go:build !windows

package workshop

import "os/exec"

// terminalJob: the terminal runs Windows PowerShell only (RunTerminal refuses elsewhere); this keeps the package
// building on the other systems.
type terminalJob struct{}

func newTerminalJob(*exec.Cmd) (*terminalJob, error) { return &terminalJob{}, nil }
func (*terminalJob) start(cmd *exec.Cmd) error       { return cmd.Start() }
func (*terminalJob) close()                          {}
