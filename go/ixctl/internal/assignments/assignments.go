// Package assignments models the operator-facing selection and status of repository-scoped
// Claude cloud tasks (ix#570, first slice). It only decides what may be offered and shows
// what is known; it never dispatches, retries, schedules, merges or holds a credential.
// The data is whatever the caller passes in (mock data in this slice).
package assignments

import (
	"errors"
	"fmt"
	"html/template"
	"io"
	"net/url"
	"sort"
	"strings"
)

// Status is the evidence-backed state of a task. Anything else, including "", is unknown.
type Status string

const (
	NotStarted   Status = "not_started"
	Acknowledged Status = "acknowledged"
	Blocked      Status = "blocked"
	Reviewing    Status = "reviewing"
	Completed    Status = "completed"
)

func (s Status) known() bool {
	switch s {
	case NotStarted, Acknowledged, Blocked, Reviewing, Completed:
		return true
	}
	return false
}

// Succeeded is true only for Completed: unknown is not success.
func (s Status) Succeeded() bool { return s == Completed }

// Tri is a verification result; the zero value is Unknown.
type Tri int

const (
	Unknown Tri = iota
	Yes
	No
)

// Provider separates "configured" (a workflow exists) from "verified" (shown to be available).
type Provider struct {
	Name         string
	Configured   bool
	Verified     Tri
	CostVerified bool
}

// Receipt links to existing GitHub evidence for a dispatch.
type Receipt struct {
	RunURL    string
	SessionID string
}

// Task is one repository-scoped assignment.
type Task struct {
	ID, Repo, Ref, IssueURL string
	Provider                Provider
	Status                  Status
	Receipt                 *Receipt
	DraftPRURL, CIURL       string
}

var (
	ErrEmpty              = errors.New("nothing selected")
	ErrTooMany            = errors.New("at most two tasks per batch")
	ErrUnknownTask        = errors.New("unknown task")
	ErrDuplicate          = errors.New("duplicate or already-dispatched task")
	ErrCostUnverified     = errors.New("cost not verified")
	ErrProviderUnverified = errors.New("provider availability not verified")
	ErrUnknownStatus      = errors.New("status unknown")
	ErrWrongConfirmation  = errors.New("confirmation phrase does not match")
)

// MaxBatch bounds an explicit selection.
const MaxBatch = 2

// Plan is an explicit selection awaiting (or holding) a separate confirmation.
// Confirming only records the operator's intent; launching stays outside this package.
type Plan struct {
	Tasks     []Task
	Confirmed bool
}

// Phrase is what the operator must type to confirm exactly this batch.
func (p *Plan) Phrase() string {
	ids := make([]string, len(p.Tasks))
	for i, t := range p.Tasks {
		ids[i] = t.ID
	}
	sort.Strings(ids)
	return "confirm " + strings.Join(ids, " + ")
}

// Confirm marks the plan confirmed only on the exact phrase.
func (p *Plan) Confirm(phrase string) error {
	if phrase != p.Phrase() {
		return ErrWrongConfirmation
	}
	p.Confirmed = true
	return nil
}

// Eligible returns nil when the task may be offered for launch, else the reason it may not.
func Eligible(t Task) error {
	switch {
	case !t.Status.known():
		return ErrUnknownStatus
	case t.Status != NotStarted:
		return ErrDuplicate // already dispatched: never re-dispatch
	case !t.Provider.Configured || t.Provider.Verified != Yes:
		return ErrProviderUnverified
	case !t.Provider.CostVerified:
		return ErrCostUnverified
	}
	return nil
}

// Select validates an explicit selection of one or two tasks. Any problem refuses the whole batch.
func Select(tasks []Task, ids []string) (*Plan, error) {
	if len(ids) == 0 {
		return nil, ErrEmpty
	}
	if len(ids) > MaxBatch {
		return nil, ErrTooMany
	}
	byID := map[string]Task{}
	for _, t := range tasks {
		byID[t.ID] = t
	}
	seenID, seenScope := map[string]bool{}, map[string]bool{}
	plan := &Plan{}
	for _, id := range ids {
		t, ok := byID[id]
		if !ok {
			return nil, fmt.Errorf("%w: %q", ErrUnknownTask, id)
		}
		scope := t.Repo + "|" + t.IssueURL
		if seenID[id] || seenScope[scope] {
			return nil, fmt.Errorf("%w: %q", ErrDuplicate, id)
		}
		seenID[id], seenScope[scope] = true, true
		if err := Eligible(t); err != nil {
			return nil, fmt.Errorf("%w: %q", err, id)
		}
		plan.Tasks = append(plan.Tasks, t)
	}
	return plan, nil
}

type row struct {
	Task
	RunURL, PRURL, CIURL, Issue string
	Availability, Blocked       string
	Selected                    bool
}

// safeLink keeps only https://github.com links; anything else is dropped.
func safeLink(s string) string {
	u, err := url.Parse(s)
	if err != nil || u.Scheme != "https" || u.Host != "github.com" {
		return ""
	}
	return u.String()
}

func availability(p Provider) string {
	c := "not configured"
	if p.Configured {
		c = "configured"
	}
	switch p.Verified {
	case Yes:
		c += ", verified"
	case No:
		c += ", verified unavailable"
	default:
		c += ", availability unverified"
	}
	if !p.CostVerified {
		c += ", cost not verified"
	}
	return c
}

var page = template.Must(template.New("assignments").Parse(`<table class="assignments">
<thead><tr><th>Task</th><th>Repository @ ref</th><th>Status</th><th>Provider</th><th>Evidence</th><th>Launch</th></tr></thead>
<tbody>
{{range .}}<tr data-task="{{.ID}}" data-status="{{.Status}}">
<td>{{if .Issue}}<a href="{{.Issue}}">{{.ID}}</a>{{else}}{{.ID}}{{end}}</td>
<td>{{.Repo}} @ {{.Ref}}</td>
<td>{{if .Status}}{{.Status}}{{else}}unknown{{end}}</td>
<td>{{.Availability}}</td>
<td>{{if .RunURL}}<a href="{{.RunURL}}">run receipt</a>{{else}}no receipt{{end}}{{if .PRURL}} <a href="{{.PRURL}}">draft PR</a>{{end}}{{if .CIURL}} <a href="{{.CIURL}}">CI</a>{{end}}</td>
<td>{{if .Blocked}}blocked: {{.Blocked}}{{else if .Selected}}selected{{else}}available{{end}}</td>
</tr>
{{end}}</tbody></table>
`))

// Render writes a script-free HTML table of the tasks with the reason any task cannot be launched.
// selected marks the tasks of an explicit plan; it may be nil.
func Render(w io.Writer, tasks []Task, selected *Plan) error {
	sel := map[string]bool{}
	if selected != nil {
		for _, t := range selected.Tasks {
			sel[t.ID] = true
		}
	}
	rows := make([]row, len(tasks))
	for i, t := range tasks {
		r := row{Task: t, PRURL: safeLink(t.DraftPRURL), CIURL: safeLink(t.CIURL), Issue: safeLink(t.IssueURL),
			Availability: availability(t.Provider), Selected: sel[t.ID]}
		if t.Receipt != nil {
			r.RunURL = safeLink(t.Receipt.RunURL)
		}
		if err := Eligible(t); err != nil {
			r.Blocked = err.Error()
		}
		rows[i] = r
	}
	return page.Execute(w, rows)
}
