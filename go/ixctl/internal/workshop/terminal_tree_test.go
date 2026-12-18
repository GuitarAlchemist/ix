package workshop

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

// TestATimedOutCommandTakesItsChildrenWithIt (Codex P2 on #544, terminal.go:164): a command stopped at its time limit
// stops with everything it started. A program it launched must not go on running after the terminal said the command
// timed out, beside the next command.
func TestATimedOutCommandTakesItsChildrenWithIt(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("the terminal runs Windows PowerShell")
	}
	s, err := Open(filepath.Join(t.TempDir(), "terminal.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	s.terminalTimeout = time.Second
	link, err := s.NewLinkInvite("https://workshop.invalid")
	if err != nil {
		t.Fatal(err)
	}
	_, pcToken, err := s.Claim(link.Code, "PC")
	if err != nil {
		t.Fatal(err)
	}

	// cmd.exe waits about 3 s, then writes late.txt: only a child that outlived its command can write it.
	late := filepath.Join(filepath.Dir(s.path), "terminal", "late.txt")
	result, err := s.RunTerminal(context.Background(), pcToken, `cmd.exe /c "ping -n 4 127.0.0.1 >nul & echo late>late.txt"`)
	if err != nil {
		t.Fatal(err)
	}
	if !result.TimedOut {
		t.Fatalf("the command must time out: %+v", result)
	}
	time.Sleep(5 * time.Second)
	if _, err := os.Stat(late); err == nil {
		t.Fatal("a child of the timed-out command kept running and wrote late.txt")
	}
}
