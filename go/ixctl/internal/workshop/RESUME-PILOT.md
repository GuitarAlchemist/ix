# Read-only Forge handoff pilot

The standalone app can be built in a disposable cloud checkout. From `go/ixctl`, run:

    go run -mod=readonly ./cmd/ixforge-site -app -out /path/to/empty/pilot

Serve that folder over an isolated static origin. Open its normal Forge URL with
`?pilot=resume`, then tap **Reprendre un chantier**. The same entrypoint without
the parameter must remain unchanged. No Desktop, pairing, provider key, dispatch,
telemetry, or new service is needed to read the pilot.

The three cards are a dated snapshot of public GitHub evidence, not current
assignment status, not a new source of truth. Use the linked issue for current
state. Do not substitute this static trial for the live-assignment work in
[#570](https://github.com/GuitarAlchemist/ix/issues/570) and
[#572](https://github.com/GuitarAlchemist/ix/pull/572).

## One-week measurement, once the preview is reachable on the phone

For three resumptions through the usual issue path and three through the pilot,
start at the landing screen and stop when the next action can be stated from
the evidence. Record elapsed seconds, whether the action was correct, and
whether the owner needed a status clarification. No passive recording. Compare
median time and correct answers, and count follow-up questions separately.
Keep the pilot only if the routine is faster without lowering correctness.
No sessions observed means no measured improvement.

## Verification in a disposable cloud environment

The regular web tests and Go workshop tests do not require Playwright. The
additional 360px smoke uses a separate test environment providing Node's
`playwright` package and an optional `CHROMIUM` path. Run
`node internal/workshop/e2e/resume-pilot.mjs /path/to/empty/pilot` from
`go/ixctl`, after exporting the app. The smoke fails on a missing
opt-in panel, narrow-screen overflow, or unexpected outbound requests.
