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

## First evidence packet: Claude on GA #623

This is a static example of the existing
[Evidence Packets convention](https://github.com/GuitarAlchemist/.github/issues/23),
not a new registry. Repository `GuitarAlchemist/ga`, issue 623, no PR from this
run; agent lane Claude Code, independent check on the same candidate
`67408f52496cc6274d8b4b79d2c2ee1307581b63`.
The [author's receipt](https://github.com/GuitarAlchemist/ga/issues/623#issuecomment-7724911228)
reports 501 pass, 0 fail, 1 skip and a barrier-removal mutation (5 fail, 2 pass).
The [Actions run](https://github.com/GuitarAlchemist/ga/actions/runs/49472989310)
listed no downloadable artifacts when checked. The independent Linux check on
.NET 10.0.104 recorded 4,055 pass, 0 fail, 11 skip in `GA.Business.ML.Tests`
with Integration, RequiresModel, Performance and Timing categories excluded.
Neither result proves the integrated coach or readiness to merge; hold on
those claims pending an end-to-end demonstration.

The card compares full reviewed and current snapshot SHAs. A different SHA
requires a new review; an unknown SHA never earns a reviewed label. The old
numbers remain historical evidence. The pilot does not fetch branch heads;
refresh the snapshot before using it for an updated branch. This adds no
workflow, credentials, raw transcripts, or new service.

To smoke-test the full static export, build without `-app` and run the same
browser test with `FORGE_ENTRY=/workshop/`. Use its exact browser URL with
`?pilot=resume`; a home-screen install does not preserve the opt-in query.
