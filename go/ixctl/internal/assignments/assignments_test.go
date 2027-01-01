package assignments

import (
	"errors"
	"strings"
	"testing"
)

func ga993() Task {
	return Task{
		ID: "ga-993", Repo: "GuitarAlchemist/ga", Ref: "main", IssueURL: "https://github.com/GuitarAlchemist/ga/issues/993",
		Provider: Provider{Name: "claude-web", Configured: true, Verified: Yes, CostVerified: true},
		Status:   NotStarted,
	}
}

func ix570() Task {
	return Task{
		ID: "ix-570", Repo: "GuitarAlchemist/ix", Ref: "claude/issue-570-20261210-0446", IssueURL: "https://github.com/GuitarAlchemist/ix/issues/570",
		Provider: Provider{Name: "claude-web", Configured: true, Verified: Yes, CostVerified: true},
		Status:   Acknowledged,
		Receipt:  &Receipt{RunURL: "https://github.com/GuitarAlchemist/ix/actions/runs/48474401100"},
	}
}

// ixNew is a second launchable task, independent of ga993 in repository and issue.
func ixNew() Task {
	t := ix570()
	t.ID, t.Status, t.Receipt = "ix-new", NotStarted, nil
	t.IssueURL = "https://github.com/GuitarAlchemist/ix/issues/999"
	return t
}

func TestSelectOneTask(t *testing.T) {
	plan, err := Select([]Task{ga993(), ixNew()}, []string{"ga-993"})
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Tasks) != 1 || plan.Tasks[0].ID != "ga-993" || plan.Confirmed {
		t.Fatalf("one selected, unconfirmed expected: %+v", plan)
	}
}

func TestSelectTwoTasksNeedsSeparateConfirmation(t *testing.T) {
	plan, err := Select([]Task{ga993(), ixNew()}, []string{"ga-993", "ix-new"})
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Tasks) != 2 || plan.Confirmed {
		t.Fatalf("selection must not confirm itself: %+v", plan)
	}
	if err := plan.Confirm("yes"); !errors.Is(err, ErrWrongConfirmation) || plan.Confirmed {
		t.Fatalf("a loose answer must be refused, got %v", err)
	}
	if err := plan.Confirm(plan.Phrase()); err != nil || !plan.Confirmed {
		t.Fatalf("exact phrase confirms, got %v", err)
	}
}

func TestSelectRefusals(t *testing.T) {
	unknownCost := ga993()
	unknownCost.Provider.CostVerified = false
	unverified := ga993()
	unverified.Provider.Verified = Unknown
	unavailable := ga993()
	unavailable.Provider.Verified = No
	notConfigured := ga993()
	notConfigured.Provider.Configured = false
	unknownStatus := ga993()
	unknownStatus.Status = Status("")
	dupIssue := ixNew()
	dupIssue.ID = "ix-new-bis"
	third := ixNew()
	third.ID, third.IssueURL = "ix-third", "https://github.com/GuitarAlchemist/ix/issues/1000"

	cases := []struct {
		name  string
		tasks []Task
		ids   []string
		want  error
	}{
		{"none", []Task{ga993()}, nil, ErrEmpty},
		{"three", []Task{ga993(), ixNew(), third}, []string{"ga-993", "ix-new", "ix-third"}, ErrTooMany},
		{"unknown id", []Task{ga993()}, []string{"nope"}, ErrUnknownTask},
		{"same id twice", []Task{ga993()}, []string{"ga-993", "ga-993"}, ErrDuplicate},
		{"same issue twice", []Task{ixNew(), dupIssue}, []string{"ix-new", "ix-new-bis"}, ErrDuplicate},
		{"cost unverified", []Task{unknownCost}, []string{"ga-993"}, ErrCostUnverified},
		{"provider availability unknown", []Task{unverified}, []string{"ga-993"}, ErrProviderUnverified},
		{"provider verified unavailable", []Task{unavailable}, []string{"ga-993"}, ErrProviderUnverified},
		{"workflow not configured", []Task{notConfigured}, []string{"ga-993"}, ErrProviderUnverified},
		{"unknown status", []Task{unknownStatus}, []string{"ga-993"}, ErrUnknownStatus},
		{"one bad refuses the whole batch", []Task{ga993(), unknownCost2()}, []string{"ga-993", "ix-cost"}, ErrCostUnverified},
	}
	for _, c := range cases {
		if _, err := Select(c.tasks, c.ids); !errors.Is(err, c.want) {
			t.Errorf("%s: want %v, got %v", c.name, c.want, err)
		}
	}
}

func unknownCost2() Task {
	t := ixNew()
	t.ID, t.Provider.CostVerified = "ix-cost", false
	return t
}

func TestInFlightTaskIsNotSelectable(t *testing.T) {
	// Acknowledged work must not be dispatched a second time.
	if _, err := Select([]Task{ix570()}, []string{"ix-570"}); !errors.Is(err, ErrDuplicate) {
		t.Fatalf("got %v", err)
	}
}

func TestUnknownIsNotSuccess(t *testing.T) {
	if Status("").Succeeded() || Status("bogus").Succeeded() {
		t.Fatal("unknown must not count as success")
	}
	if !Completed.Succeeded() {
		t.Fatal("completed is the only success")
	}
}

func TestRenderShowsStatusesSeparatelyAndReceiptLinks(t *testing.T) {
	done := ix570()
	done.Status = Completed
	done.DraftPRURL = "https://github.com/GuitarAlchemist/ix/pull/571"
	var sb strings.Builder
	if err := Render(&sb, []Task{ga993(), done}, nil); err != nil {
		t.Fatal(err)
	}
	out := sb.String()
	for _, want := range []string{
		"GuitarAlchemist/ga @ main", "claude/issue-570-20261210-0446",
		"https://github.com/GuitarAlchemist/ix/actions/runs/48474401100",
		"https://github.com/GuitarAlchemist/ix/pull/571",
		`data-status="not_started"`, `data-status="completed"`,
		"no receipt", "configured, verified",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	if strings.Contains(out, "<script") {
		t.Error("no script in the display")
	}
}

func TestRenderRefusesNonGitHubLinks(t *testing.T) {
	bad := ga993()
	bad.Receipt = &Receipt{RunURL: "javascript:alert(1)"}
	bad.DraftPRURL = "https://evil.example/pull/1"
	var sb strings.Builder
	if err := Render(&sb, []Task{bad}, nil); err != nil {
		t.Fatal(err)
	}
	out := sb.String()
	if strings.Contains(out, "javascript:") || strings.Contains(out, "evil.example") {
		t.Fatalf("non-GitHub link rendered:\n%s", out)
	}
}

func TestRenderShowsBlockReasonAndUnknownStatus(t *testing.T) {
	c := ga993()
	c.Provider.CostVerified = false
	u := ixNew()
	u.Status = ""
	var sb strings.Builder
	if err := Render(&sb, []Task{c, u}, nil); err != nil {
		t.Fatal(err)
	}
	out := sb.String()
	for _, want := range []string{"blocked: cost not verified", "blocked: status unknown", "<td>unknown</td>"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestRenderMarksSelected(t *testing.T) {
	plan, err := Select([]Task{ga993(), ixNew()}, []string{"ga-993"})
	if err != nil {
		t.Fatal(err)
	}
	var sb strings.Builder
	if err := Render(&sb, []Task{ga993(), ixNew()}, plan); err != nil {
		t.Fatal(err)
	}
	if strings.Count(sb.String(), "selected") != 1 {
		t.Fatalf("exactly one task selected:\n%s", sb.String())
	}
}
