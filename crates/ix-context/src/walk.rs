//! Walker with four MVP strategies over the resolved project graph.
//!
//! The [`Walker`] wraps a [`crate::index::ProjectIndex`] and a
//! [`crate::resolve::CallSiteResolver`], lazily computes a global reverse
//! adjacency from the per-file call graphs, and produces replayable
//! [`ContextBundle`]s via one of four strategies.
//!
//! # MVP scope
//!
//! - **Caller/callee** walks operate on **free functions only**. A call made
//!   in a method, or in a function that another of the same name hides from
//!   the index, is never credited to its homonym. Full method-as-caller
//!   support is deferred to v2. A callers walk counts the calls it could not
//!   follow and says so in its trace.
//! - **Git co-change** uses [`ix_code::trajectory::compute_trajectory`]
//!   internally; the walk can only succeed when the workspace is a git
//!   working tree. Outside a git working tree the walk returns an empty
//!   bundle with a single `BudgetSkip` trace step explaining why.
//! - **Module siblings** is a purely structural walk — it does not touch
//!   the call graph, just the symbol table.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use ix_code::semantic::{CallEdge, CalleeHint};
use ix_types::Hexavalent;
use serde::{Deserialize, Serialize};

use crate::index::{DefSite, FileIndex, ProjectIndex, SymbolKey};
use crate::model::{
    ContextBundle, ContextEdge, ContextNode, EdgeProvenance, FunctionNode, NodeMeta,
    NodeProvenance, ResolvedOrAmbiguous, WalkAction, WalkStep,
};
use crate::resolve::CallSiteResolver;

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

/// Budget constraints enforced on every walk.
///
/// When the walker hits any of the three caps it stops visiting new nodes,
/// records a [`WalkAction::Truncated`] step, and returns a bundle with
/// `truncated = true`. Truncated bundles are still valid results — never
/// discarded silently.
///
/// `timeout` is cooperative, not a hard deadline: the walker reads the clock
/// between two steps and never interrupts one, so a walk can overrun by the
/// step in progress.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WalkBudget {
    pub max_nodes: usize,
    pub max_edges: usize,
    pub timeout: Duration,
}

impl WalkBudget {
    /// A generous default useful for tests and small walks.
    pub fn default_generous() -> Self {
        Self {
            max_nodes: 1024,
            max_edges: 4096,
            timeout: Duration::from_secs(30),
        }
    }
}

/// The four MVP walk strategies from the brainstorm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WalkStrategy {
    /// BFS over reverse call edges from the root: who calls this function?
    CallersTransitive { max_depth: u8 },
    /// BFS over forward call edges from the root: what does this function call?
    CalleesTransitive { max_depth: u8 },
    /// Enumerate all functions in the same `(crate, module_path)` as the root.
    ModuleSiblings,
    /// Find files that co-change with the root's file in git history,
    /// filtered by `min_commits_shared`.
    GitCochange { min_commits_shared: u32 },
}

impl WalkStrategy {
    fn name(self) -> &'static str {
        match self {
            WalkStrategy::CallersTransitive { .. } => "callers_transitive",
            WalkStrategy::CalleesTransitive { .. } => "callees_transitive",
            WalkStrategy::ModuleSiblings => "module_siblings",
            WalkStrategy::GitCochange { .. } => "git_cochange",
        }
    }
}

/// Calls grouped by the bare name of their target, each with the path and the
/// index of its file.
type CallsByName<'i> = HashMap<&'i str, Vec<(&'i str, &'i FileIndex, &'i CallEdge)>>;

/// The walker. Owns a resolver and a lazily-computed reverse adjacency,
/// borrows the index.
pub struct Walker<'a> {
    index: &'a ProjectIndex,
    resolver: CallSiteResolver<'a>,
}

impl<'a> Walker<'a> {
    /// Construct a walker over an existing index.
    pub fn new(index: &'a ProjectIndex) -> Self {
        Self {
            index,
            resolver: CallSiteResolver::new(index),
        }
    }

    /// Walk the graph starting from a fully-qualified free-function path
    /// like `"ix_math::eigen::jacobi"`.
    ///
    /// Returns a [`ContextBundle`] that is always well-formed even when
    /// truncated, the root is not found, or git history is unavailable.
    /// Failures manifest as bundles with zero edges and an explanatory
    /// trace step, not errors.
    pub fn walk_from_free_fn(
        &self,
        qualified: &str,
        strategy: WalkStrategy,
        budget: WalkBudget,
    ) -> ContextBundle {
        let start = Instant::now();
        let strategy_name = strategy.name().to_string();

        let Some(root_def) = self
            .index
            .symbols
            .get(&SymbolKey::FreeFn(qualified.to_string()))
            .cloned()
        else {
            // Unknown root — return an empty bundle with an explanatory trace.
            return ContextBundle {
                root: format!("unresolved:{qualified}"),
                strategy: strategy_name,
                nodes: Vec::new(),
                edges: Vec::new(),
                unresolved_count: 0,
                walk_trace: vec![WalkStep {
                    step: 0,
                    node_id: format!("unresolved:{qualified}"),
                    action: WalkAction::BudgetSkip {
                        reason: format!("root {qualified} not found in symbol table"),
                    },
                }],
                truncated: false,
                possible: Vec::new(),
            };
        };

        let root_name = qualified
            .rsplit("::")
            .next()
            .unwrap_or(qualified)
            .to_string();
        let root_id = root_def.to_fn_id(&root_name);

        let mut bundle = ContextBundle {
            root: root_id.clone(),
            strategy: strategy_name,
            nodes: Vec::new(),
            edges: Vec::new(),
            unresolved_count: 0,
            walk_trace: vec![WalkStep {
                step: 0,
                node_id: root_id.clone(),
                action: WalkAction::Start,
            }],
            truncated: false,
            possible: Vec::new(),
        };

        // Seed the bundle with the root node.
        let root_node =
            function_node_from_def(&root_def, &root_name, qualified, Hexavalent::Unknown);
        bundle.nodes.push(root_node);
        bundle.walk_trace.push(WalkStep {
            step: 1,
            node_id: root_id.clone(),
            action: WalkAction::VisitNode,
        });

        // Dispatch.
        match strategy {
            WalkStrategy::CallersTransitive { max_depth } => {
                self.walk_callers(
                    &root_id,
                    &root_def,
                    &root_name,
                    max_depth,
                    budget,
                    start,
                    &mut bundle,
                );
            }
            WalkStrategy::CalleesTransitive { max_depth } => {
                self.walk_callees(
                    &root_id,
                    &root_def,
                    &root_name,
                    max_depth,
                    budget,
                    start,
                    &mut bundle,
                );
            }
            WalkStrategy::ModuleSiblings => {
                self.walk_siblings(&root_id, &root_def, &root_name, budget, start, &mut bundle);
            }
            WalkStrategy::GitCochange { min_commits_shared } => {
                self.walk_cochange(
                    &root_id,
                    &root_def,
                    min_commits_shared,
                    budget,
                    start,
                    &mut bundle,
                );
            }
        }

        if !bundle.truncated {
            let step_n = bundle.walk_trace.len();
            bundle.walk_trace.push(WalkStep {
                step: step_n,
                node_id: root_id,
                action: WalkAction::Complete,
            });
        }

        bundle.unresolved_count = bundle
            .edges
            .iter()
            .filter(|e| {
                matches!(
                    e.to,
                    ResolvedOrAmbiguous::Ambiguous { .. } | ResolvedOrAmbiguous::Unresolved { .. }
                )
            })
            .count();

        bundle
    }

    // ── Callers-transitive ──────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn walk_callers(
        &self,
        root_id: &str,
        _root_def: &DefSite,
        root_name: &str,
        max_depth: u8,
        budget: WalkBudget,
        start: Instant,
        bundle: &mut ContextBundle,
    ) {
        // Built by the first node that needs it: a walk with no budget or no
        // depth must not pay for a pass over the whole index.
        let mut table: Option<CallsByName> = None;

        // What the walk leaves out goes in the trace: an incomplete answer must
        // not read as complete.
        let mut stopped_at = 0usize;
        let mut depth_limited = 0usize;
        let mut non_free_callers = 0usize;
        let mut unresolved = 0usize;

        // BFS from root outward over reverse edges. Each node is popped once,
        // so cycles end and every call is recorded once.
        let mut frontier: VecDeque<(String, String, u8)> = VecDeque::new();
        frontier.push_back((root_id.to_string(), root_name.to_string(), 0));
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(root_id.to_string());

        'walk: while let Some((node_id, node_name, depth)) = frontier.pop_front() {
            if self.budget_exceeded(&budget, start, bundle) {
                stopped_at += 1;
                break;
            }
            if depth >= max_depth {
                depth_limited += 1;
                continue;
            }
            let calls = match &table {
                Some(calls) => calls,
                None => {
                    let stop = |b: &mut ContextBundle| self.budget_exceeded(&budget, start, b);
                    match self.free_fn_calls_by_name(root_id, stop, bundle) {
                        Some(calls) => table.insert(calls),
                        None => {
                            stopped_at += 1;
                            break;
                        }
                    }
                }
            };
            for (file_path, file_index, call) in calls.get(node_name.as_str()).into_iter().flatten()
            {
                if self.budget_exceeded(&budget, start, bundle) {
                    stopped_at += 1;
                    break 'walk;
                }

                let target = self.resolve_call(file_path, file_index, call);
                let calls_node = match &target {
                    ResolvedOrAmbiguous::Resolved { id } => *id == node_id,
                    ResolvedOrAmbiguous::Ambiguous { candidates } => candidates.contains(&node_id),
                    ResolvedOrAmbiguous::Unresolved { .. } => {
                        // A nested function that the index does not list is not
                        // this node: nothing is missing.
                        unresolved += usize::from(call.nested_callee_start_byte.is_none());
                        false
                    }
                };
                if !calls_node {
                    continue;
                }

                // For MVP, only free-fn callers are handled.
                let Some(caller_def) = file_index
                    .free_fns
                    .get(&call.caller)
                    .filter(|def| call.caller_start_byte == Some(def.start_byte))
                else {
                    non_free_callers += 1;
                    continue;
                };
                let caller_id = caller_def.to_fn_id(&call.caller);

                // Add edge from caller -> current node, as the resolver gave it:
                // an ambiguous call is a possible call into the node, and the
                // callers beyond it are possible callers.
                bundle.edges.push(ContextEdge {
                    from: caller_id.clone(),
                    to: target.clone(),
                    provenance: EdgeProvenance::AstCall {
                        call_site_line: call.call_site_line,
                    },
                    weight: 1.0,
                    belief: Hexavalent::Unknown,
                });
                push_step(bundle, &caller_id, WalkAction::TraverseEdge { target });

                if visited.insert(caller_id.clone()) {
                    let caller_qualified = build_qualified_path(
                        &file_index.crate_name,
                        &file_index.module_path,
                        &call.caller,
                    );
                    bundle.nodes.push(function_node_from_def(
                        caller_def,
                        &call.caller,
                        &caller_qualified,
                        Hexavalent::Unknown,
                    ));
                    push_step(bundle, &caller_id, WalkAction::VisitNode);
                    frontier.push_back((caller_id, call.caller.clone(), depth + 1));
                }
            }
        }

        if bundle.truncated {
            stopped_at += frontier.len();
        }
        bundle.possible = reached_only_through_ambiguity(root_id, bundle);
        for (count, what) in [
            (
                stopped_at,
                "function(s) reached when the budget ran out: their callers may be missing"
                    .to_string(),
            ),
            (
                depth_limited,
                format!(
                    "function(s) at max_depth={max_depth}: their own callers were not looked up"
                ),
            ),
            (
                non_free_callers,
                "call(s) from methods, or from functions hidden by another of the same name: \
                 not followed"
                    .to_string(),
            ),
            (
                unresolved,
                "call(s) to a function of the same name: target not resolved, callers may be missing"
                    .to_string(),
            ),
            (
                bundle.possible.len(),
                "function(s) reached only through an ambiguous call: possible callers, not certain ones"
                    .to_string(),
            ),
        ] {
            if count > 0 {
                let reason = format!("{count} {what}");
                push_step(bundle, root_id, WalkAction::BudgetSkip { reason });
            }
        }
    }

    // ── Callees-transitive ──────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn walk_callees(
        &self,
        root_id: &str,
        root_def: &DefSite,
        root_name: &str,
        max_depth: u8,
        budget: WalkBudget,
        start: Instant,
        bundle: &mut ContextBundle,
    ) {
        // For each node in the frontier, find its file, look up its
        // outgoing calls in the per-file call graph, and resolve each.
        let mut frontier: VecDeque<(String, DefSite, String, u8)> = VecDeque::new();
        frontier.push_back((
            root_id.to_string(),
            root_def.clone(),
            root_name.to_string(),
            0,
        ));
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(root_id.to_string());

        while let Some((node_id, def, name, depth)) = frontier.pop_front() {
            if self.budget_exceeded(&budget, start, bundle) {
                return;
            }
            if depth >= max_depth {
                continue;
            }
            let Some(file_index) = self.index.files.get(&def.file) else {
                continue;
            };
            for edge in &file_index.call_graph.edges {
                if edge.caller != name || edge.caller_start_byte != Some(def.start_byte) {
                    continue;
                }
                if self.budget_exceeded(&budget, start, bundle) {
                    return;
                }
                let resolved = self.resolve_call(&def.file, file_index, edge);

                let ctx_edge = ContextEdge {
                    from: node_id.clone(),
                    to: resolved.clone(),
                    provenance: EdgeProvenance::AstCall {
                        call_site_line: edge.call_site_line,
                    },
                    weight: 1.0,
                    belief: Hexavalent::Unknown,
                };
                bundle.edges.push(ctx_edge);
                let step_n = bundle.walk_trace.len();
                bundle.walk_trace.push(WalkStep {
                    step: step_n,
                    node_id: node_id.clone(),
                    action: WalkAction::TraverseEdge {
                        target: resolved.clone(),
                    },
                });

                if let ResolvedOrAmbiguous::Resolved { id } = resolved {
                    if visited.insert(id.clone()) {
                        if let Some((target_def, target_name, qualified)) =
                            lookup_def_by_fn_id(self.index, &id)
                        {
                            let node = function_node_from_def(
                                &target_def,
                                &target_name,
                                &qualified,
                                Hexavalent::Unknown,
                            );
                            bundle.nodes.push(node);
                            let step_n = bundle.walk_trace.len();
                            bundle.walk_trace.push(WalkStep {
                                step: step_n,
                                node_id: id.clone(),
                                action: WalkAction::VisitNode,
                            });
                            frontier.push_back((id, target_def, target_name, depth + 1));
                        }
                    }
                }
            }
        }
    }

    // ── Module siblings ─────────────────────────────────────────────────

    fn walk_siblings(
        &self,
        root_id: &str,
        root_def: &DefSite,
        root_name: &str,
        budget: WalkBudget,
        start: Instant,
        bundle: &mut ContextBundle,
    ) {
        // Sort file entries for deterministic iteration — the replay
        // contract requires that two walks over the same ProjectIndex
        // produce bit-identical bundles, and HashMap iteration order is
        // only stable within a single process.
        let mut file_entries: Vec<(&String, &crate::index::FileIndex)> =
            self.index.files.iter().collect();
        file_entries.sort_by(|a, b| a.0.cmp(b.0));

        for (path, fi) in file_entries {
            if fi.crate_name != root_def.crate_name || fi.module_path != root_def.module_path {
                continue;
            }
            let mut fn_entries: Vec<(&String, &DefSite)> = fi.free_fns.iter().collect();
            fn_entries.sort_by(|a, b| a.0.cmp(b.0));

            for (name, def) in fn_entries {
                if self.budget_exceeded(&budget, start, bundle) {
                    return;
                }
                // Skip the root itself.
                if path == &root_def.file && name == root_name {
                    continue;
                }
                let qualified = build_qualified_path(&fi.crate_name, &fi.module_path, name);
                let sibling_id = def.to_fn_id(name);
                let node = function_node_from_def(def, name, &qualified, Hexavalent::Unknown);
                bundle.nodes.push(node);
                let step_n = bundle.walk_trace.len();
                bundle.walk_trace.push(WalkStep {
                    step: step_n,
                    node_id: sibling_id.clone(),
                    action: WalkAction::VisitNode,
                });

                let edge = ContextEdge {
                    from: root_id.to_string(),
                    to: ResolvedOrAmbiguous::Resolved {
                        id: sibling_id.clone(),
                    },
                    provenance: EdgeProvenance::Sibling {
                        parent_module: fi.module_path.join("::"),
                    },
                    weight: 1.0,
                    belief: Hexavalent::Unknown,
                };
                bundle.edges.push(edge);
                let step_n = bundle.walk_trace.len();
                bundle.walk_trace.push(WalkStep {
                    step: step_n,
                    node_id: root_id.to_string(),
                    action: WalkAction::TraverseEdge {
                        target: ResolvedOrAmbiguous::Resolved { id: sibling_id },
                    },
                });
            }
        }
    }

    // ── Git co-change ───────────────────────────────────────────────────

    fn walk_cochange(
        &self,
        root_id: &str,
        root_def: &DefSite,
        min_commits_shared: u32,
        budget: WalkBudget,
        start: Instant,
        bundle: &mut ContextBundle,
    ) {
        // Best-effort git-history walk. `git2::Repository::open` walks up
        // to find a .git/ directory; if there isn't one, we gracefully
        // emit a BudgetSkip and exit.
        let repo = match git2::Repository::open(&self.index.workspace_root) {
            Ok(r) => r,
            Err(e) => {
                let step_n = bundle.walk_trace.len();
                bundle.walk_trace.push(WalkStep {
                    step: step_n,
                    node_id: root_id.to_string(),
                    action: WalkAction::BudgetSkip {
                        reason: format!("git2::open failed: {e}"),
                    },
                });
                return;
            }
        };

        // Collect all files co-changed with the root's file. We walk at
        // most `max_nodes * 4` commits to stay within budget regardless of
        // repo history depth.
        let target_file = &root_def.file;
        let mut cochange_counts: HashMap<String, u32> = HashMap::new();
        let mut commit_count = 0usize;
        let commit_cap = budget.max_nodes.saturating_mul(4).max(64);

        let Ok(mut revwalk) = repo.revwalk() else {
            return;
        };
        let _ = revwalk.set_sorting(git2::Sort::TIME);
        if revwalk.push_head().is_err() {
            return;
        }

        for oid_result in revwalk {
            if commit_count >= commit_cap {
                break;
            }
            if self.budget_exceeded(&budget, start, bundle) {
                return;
            }
            let Ok(oid) = oid_result else {
                continue;
            };
            let Ok(commit) = repo.find_commit(oid) else {
                continue;
            };
            let Ok(tree) = commit.tree() else {
                continue;
            };
            let parent_tree = if commit.parent_count() > 0 {
                commit.parent(0).ok().and_then(|p| p.tree().ok())
            } else {
                None
            };
            let diff = match repo.diff_tree_to_tree(parent_tree.as_ref(), Some(&tree), None) {
                Ok(d) => d,
                Err(_) => continue,
            };
            let mut touched: HashSet<String> = HashSet::new();
            let _ = diff.foreach(
                &mut |delta, _| {
                    if let Some(path) = delta.new_file().path().or_else(|| delta.old_file().path())
                    {
                        if let Some(p) = path.to_str() {
                            touched.insert(p.replace('\\', "/"));
                        }
                    }
                    true
                },
                None,
                None,
                None,
            );

            if touched.contains(target_file) {
                for other in touched.iter().filter(|p| *p != target_file) {
                    *cochange_counts.entry(other.clone()).or_insert(0) += 1;
                }
            }
            commit_count += 1;
        }

        // Emit edges for co-changed files that cleared the threshold.
        // Sort by file path for deterministic iteration order (HashMap
        // order is only stable within one process — the replay contract
        // requires cross-process stability).
        let mut cochange_entries: Vec<(String, u32)> = cochange_counts.into_iter().collect();
        cochange_entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (other_file, count) in cochange_entries {
            if count < min_commits_shared {
                continue;
            }
            if self.budget_exceeded(&budget, start, bundle) {
                return;
            }
            let confidence = (count as f64 / commit_count.max(1) as f64).min(1.0);
            let other_id = crate::model::file_id(&other_file);
            let other_node = ContextNode::File(crate::model::FileNode {
                meta: NodeMeta {
                    id: other_id.clone(),
                    label: other_file.clone(),
                    belief: Hexavalent::Unknown,
                    provenance: NodeProvenance::GitHistory {
                        commit: "revwalk".to_string(),
                    },
                },
                path: other_file.clone(),
            });
            bundle.nodes.push(other_node);
            let step_n = bundle.walk_trace.len();
            bundle.walk_trace.push(WalkStep {
                step: step_n,
                node_id: other_id.clone(),
                action: WalkAction::VisitNode,
            });

            let edge = ContextEdge {
                from: root_id.to_string(),
                to: ResolvedOrAmbiguous::Resolved {
                    id: other_id.clone(),
                },
                provenance: EdgeProvenance::GitCochange {
                    commits_shared: count,
                    confidence,
                },
                weight: count as f64,
                belief: Hexavalent::Unknown,
            };
            bundle.edges.push(edge);
        }
    }

    // ── Call targets ────────────────────────────────────────────────────

    /// Resolve the target of one call of `file_index`. A bare call to a function
    /// nested around it reaches that one, whatever the index lists under the
    /// same name.
    fn resolve_call(
        &self,
        file_path: &str,
        file_index: &FileIndex,
        call: &CallEdge,
    ) -> ResolvedOrAmbiguous {
        if let Some(start_byte) = call.nested_callee_start_byte {
            let name = call.callee_name();
            return match file_index.free_fns.get(name) {
                Some(def) if def.start_byte == start_byte => ResolvedOrAmbiguous::Resolved {
                    id: def.to_fn_id(name),
                },
                _ => ResolvedOrAmbiguous::Unresolved {
                    hint: name.to_string(),
                },
            };
        }
        self.resolver.resolve(
            &call.callee_hint,
            file_path,
            &file_index.crate_name,
            &file_index.module_path,
        )
    }

    // ── Reverse adjacency ───────────────────────────────────────────────

    /// Group every call in the workspace that may reach a free function by the
    /// bare name of its target. Nothing is resolved here: the walk resolves only
    /// the calls that carry the name of a node it visits.
    ///
    /// Method calls are left out, since they never resolve to a free function. A
    /// call through a renamed import (`use a::f as g; g()`) is listed under both
    /// names.
    ///
    /// `stop` is asked before each file and every [`CALLS_BETWEEN_CHECKS`] calls
    /// inside one, since a single generated file can hold most of the calls. Only
    /// the sort of the file names runs unchecked. When `stop` says yes, the trace
    /// says how far the reading went and there is no table: half of one would
    /// give answers that depend on the speed of the machine.
    fn free_fn_calls_by_name(
        &self,
        root_id: &str,
        stop: impl Fn(&mut ContextBundle) -> bool,
        bundle: &mut ContextBundle,
    ) -> Option<CallsByName<'_>> {
        let mut out = CallsByName::new();

        // Sort file entries for deterministic construction. HashMap iteration
        // is per-process stable but not cross-process stable, and the replay
        // contract demands the latter.
        let mut file_entries: Vec<(&String, &FileIndex)> = self.index.files.iter().collect();
        file_entries.sort_by(|a, b| a.0.cmp(b.0));

        let files = file_entries.len();
        for (read, (file_path, file_index)) in file_entries.into_iter().enumerate() {
            let stopped = |bundle: &mut ContextBundle| {
                let yes = stop(bundle);
                if yes {
                    let reason =
                        format!("calls read in {read} of {files} file(s): no caller looked up");
                    push_step(bundle, root_id, WalkAction::BudgetSkip { reason });
                }
                yes
            };
            if stopped(bundle) {
                return None;
            }
            #[cfg(test)]
            FILES_READ.with(|n| n.set(n.get() + 1));
            for (nth, edge) in file_index.call_graph.edges.iter().enumerate() {
                if nth > 0 && nth % CALLS_BETWEEN_CHECKS == 0 && stopped(bundle) {
                    return None;
                }
                let name = match &edge.callee_hint {
                    CalleeHint::MethodCall { .. } => continue,
                    hint => hint.name(),
                };
                let entry = (file_path.as_str(), file_index, edge);
                out.entry(name).or_default().push(entry);
                if let CalleeHint::Bare { name } = &edge.callee_hint {
                    if let Some(original) = file_index
                        .use_aliases
                        .get(name)
                        .and_then(|path| path.last())
                    {
                        if original != name {
                            out.entry(original.as_str()).or_default().push(entry);
                        }
                    }
                }
            }
        }

        Some(out)
    }

    // ── Budget ──────────────────────────────────────────────────────────

    fn budget_exceeded(
        &self,
        budget: &WalkBudget,
        start: Instant,
        bundle: &mut ContextBundle,
    ) -> bool {
        let reason = if bundle.nodes.len() >= budget.max_nodes {
            Some(format!("max_nodes={} reached", budget.max_nodes))
        } else if bundle.edges.len() >= budget.max_edges {
            Some(format!("max_edges={} reached", budget.max_edges))
        } else if start.elapsed() >= budget.timeout {
            Some(format!("timeout={:?} reached", budget.timeout))
        } else {
            None
        };

        if let Some(reason) = reason {
            if !bundle.truncated {
                bundle.truncated = true;
                let step_n = bundle.walk_trace.len();
                bundle.walk_trace.push(WalkStep {
                    step: step_n,
                    node_id: bundle.root.clone(),
                    action: WalkAction::Truncated { reason },
                });
            }
            true
        } else {
            false
        }
    }
}

/// How many calls of one file are read between two looks at the budget.
const CALLS_BETWEEN_CHECKS: usize = 256;

#[cfg(test)]
thread_local! {
    /// Files read by [`Walker::free_fn_calls_by_name`], so that a test can tell
    /// whether a walk paid for the table.
    static FILES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The nodes of a callers walk that no chain of resolved calls links to the
/// root, in visit order.
///
/// A call can be resolved and still lead nowhere certain: when `a` may call the
/// root and `b` surely calls `a`, `b` is only a possible caller of the root. It
/// is settled on the finished walk, because a node first met through an
/// ambiguous call can turn out to have a certain chain further on, and its own
/// callers with it.
fn reached_only_through_ambiguity(root_id: &str, bundle: &ContextBundle) -> Vec<String> {
    let mut callers: HashMap<&str, Vec<&str>> = HashMap::new();
    for edge in &bundle.edges {
        if let ResolvedOrAmbiguous::Resolved { id } = &edge.to {
            callers.entry(id).or_default().push(&edge.from);
        }
    }
    let mut certain: HashSet<&str> = HashSet::from([root_id]);
    let mut frontier = vec![root_id];
    while let Some(id) = frontier.pop() {
        for caller in callers.get(id).into_iter().flatten() {
            if certain.insert(caller) {
                frontier.push(caller);
            }
        }
    }
    bundle
        .nodes
        .iter()
        .map(ContextNode::id)
        .filter(|id| !certain.contains(id))
        .map(str::to_string)
        .collect()
}

/// Append one step to the replayable trace.
fn push_step(bundle: &mut ContextBundle, node_id: &str, action: WalkAction) {
    bundle.walk_trace.push(WalkStep {
        step: bundle.walk_trace.len(),
        node_id: node_id.to_string(),
        action,
    });
}

fn build_qualified_path(crate_name: &str, module_path: &[String], name: &str) -> String {
    if module_path.is_empty() {
        format!("{crate_name}::{name}")
    } else {
        format!("{crate_name}::{}::{name}", module_path.join("::"))
    }
}

fn function_node_from_def(
    def: &DefSite,
    name: &str,
    qualified: &str,
    belief: Hexavalent,
) -> ContextNode {
    let id = def.to_fn_id(name);
    ContextNode::Function(FunctionNode {
        meta: NodeMeta {
            id,
            label: name.to_string(),
            belief,
            provenance: NodeProvenance::TreeSitter {
                file: def.file.clone(),
                span: (def.line_start, def.line_end),
            },
        },
        qualified: qualified.to_string(),
        file: def.file.clone(),
        span: Some((def.line_start, def.line_end)),
    })
}

/// Find the DefSite for a given stable fn_id by linear scan.
///
/// Returns `(def, bare_name, qualified_path)`. Returns `None` if the ID
/// does not match any symbol. O(workspace_size) — acceptable for MVP
/// walks which are budget-bounded.
///
/// Scans in sorted key order for deterministic resolution — when the
/// same fn_id could match more than one symbol (unlikely given how
/// fn_id encodes file+span, but defensive), we want the first match
/// to be stable across process invocations.
fn lookup_def_by_fn_id(index: &ProjectIndex, id: &str) -> Option<(DefSite, String, String)> {
    let mut entries: Vec<(&SymbolKey, &DefSite)> = index.symbols.iter().collect();
    entries.sort_by(|a, b| format!("{:?}", a.0).cmp(&format!("{:?}", b.0)));
    for (key, def) in entries {
        let candidate_name = match key {
            SymbolKey::FreeFn(path) => path.rsplit("::").next().unwrap_or(path).to_string(),
            SymbolKey::InherentMethod { method, .. } => method.clone(),
            SymbolKey::TraitMethod { method, .. } => method.clone(),
        };
        if def.to_fn_id(&candidate_name) == id {
            let qualified = match key {
                SymbolKey::FreeFn(path) => path.clone(),
                SymbolKey::InherentMethod { ty, method } => format!("{ty}::{method}"),
                SymbolKey::TraitMethod {
                    trait_name,
                    ty,
                    method,
                } => format!("{trait_name}::{ty}::{method}"),
            };
            return Some((def.clone(), candidate_name, qualified));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_fixture(dir: &std::path::Path, files: &[(&str, &str)]) {
        for (rel, contents) in files {
            let path = dir.join(rel);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create_dir_all");
            }
            fs::write(&path, contents).expect("write fixture");
        }
    }

    fn build_index(files: &[(&str, &str)]) -> (tempfile::TempDir, ProjectIndex) {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_fixture(tmp.path(), files);
        let idx = ProjectIndex::build(tmp.path()).expect("build");
        (tmp, idx)
    }

    // ── Callers-transitive ─────────────────────────────────────────────

    #[test]
    fn callers_transitive_finds_single_caller() {
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "crates/mini/src/lib.rs",
                r#"
pub mod eigen;
pub fn consumer() {
    crate::eigen::jacobi();
}
"#,
            ),
            ("crates/mini/src/eigen.rs", "pub fn jacobi() {}\n"),
        ];
        let (_tmp, idx) = build_index(files);
        let walker = Walker::new(&idx);
        let bundle = walker.walk_from_free_fn(
            "mini::eigen::jacobi",
            WalkStrategy::CallersTransitive { max_depth: 3 },
            WalkBudget::default_generous(),
        );
        assert!(!bundle.truncated);
        // Root + consumer
        assert!(
            bundle.nodes.len() >= 2,
            "expected >= 2 nodes, got {}: {:#?}",
            bundle.nodes.len(),
            bundle.nodes
        );
        // At least one edge into jacobi
        assert!(
            bundle.edges.iter().any(
                |e| matches!(&e.to, ResolvedOrAmbiguous::Resolved { id } if id.contains("jacobi"))
            ),
            "no edge into jacobi, edges: {:#?}",
            bundle.edges
        );
    }

    /// Index a one-crate workspace named `mini` whose `lib.rs` is `lib`.
    fn mini(lib: &str) -> (tempfile::TempDir, ProjectIndex) {
        build_index(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("crates/mini/src/lib.rs", lib),
        ])
    }

    fn callers(idx: &ProjectIndex, root: &str, max_depth: u8, budget: WalkBudget) -> ContextBundle {
        Walker::new(idx).walk_from_free_fn(
            root,
            WalkStrategy::CallersTransitive { max_depth },
            budget,
        )
    }

    fn labels(bundle: &ContextBundle) -> Vec<&str> {
        bundle
            .nodes
            .iter()
            .filter_map(|n| match n {
                ContextNode::Function(f) => Some(f.meta.label.as_str()),
                _ => None,
            })
            .collect()
    }

    fn skips(bundle: &ContextBundle) -> Vec<&str> {
        bundle
            .walk_trace
            .iter()
            .filter_map(|s| match &s.action {
                WalkAction::BudgetSkip { reason } => Some(reason.as_str()),
                _ => None,
            })
            .collect()
    }

    const CHAIN: &str = "pub fn c() {}\npub fn b() { c(); }\npub fn a() { b(); }\n";

    #[test]
    fn callers_transitive_reaches_the_callers_of_callers() {
        let (_tmp, idx) = mini(CHAIN);
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c", "b", "a"]);
        assert_eq!(bundle.edges.len(), 2);
        assert!(!bundle.truncated);
        assert!(skips(&bundle).is_empty(), "{:?}", skips(&bundle));
    }

    #[test]
    fn callers_transitive_says_when_max_depth_stops_it() {
        let (_tmp, idx) = mini(CHAIN);
        let bundle = callers(&idx, "mini::c", 1, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c", "b"]);
        assert_eq!(
            skips(&bundle),
            ["1 function(s) at max_depth=1: their own callers were not looked up"]
        );
    }

    #[test]
    fn callers_transitive_ends_on_cycles_and_records_each_call_once() {
        let (_tmp, idx) =
            mini("pub fn a() { b(); }\npub fn b() { c(); b(); }\npub fn c() { a(); }\n");
        let bundle = callers(&idx, "mini::a", 64, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["a", "c", "b"]);
        assert_eq!(bundle.edges.len(), 4);
        assert!(!bundle.truncated);
    }

    #[test]
    fn callers_transitive_stops_at_the_node_budget_below_the_first_level() {
        let (_tmp, idx) = mini(CHAIN);
        let budget = WalkBudget {
            max_nodes: 2,
            ..WalkBudget::default_generous()
        };
        let bundle = callers(&idx, "mini::c", 3, budget);
        assert_eq!(labels(&bundle), ["c", "b"]);
        assert!(bundle.truncated);
    }

    #[test]
    fn callers_transitive_says_which_calls_it_did_not_follow() {
        let (_tmp, idx) = mini(
            "pub fn c() {}\npub struct S;\nimpl S { pub fn m(&self) { c(); } }\n\
             pub fn d() { elsewhere::c(); }\n",
        );
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c"]);
        assert_eq!(
            skips(&bundle),
            [
                NOT_LISTED,
                "1 call(s) to a function of the same name: target not resolved, callers may be missing",
            ]
        );
    }

    #[test]
    fn callers_transitive_follows_a_renamed_import() {
        let (_tmp, idx) = build_index(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "crates/mini/src/lib.rs",
                "pub mod eigen;\nuse crate::eigen::jacobi as j;\npub fn consumer() { j(); }\n",
            ),
            ("crates/mini/src/eigen.rs", "pub fn jacobi() {}\n"),
        ]);
        let bundle = callers(
            &idx,
            "mini::eigen::jacobi",
            3,
            WalkBudget::default_generous(),
        );
        assert_eq!(labels(&bundle), ["jacobi", "consumer"]);
    }

    /// The calls the walk recorded, as (line of the caller, line of the call).
    fn calls(bundle: &ContextBundle) -> Vec<(usize, usize)> {
        let line = |id: &str| -> usize {
            let after = id.rsplit("#L").next().expect("an id has a line range");
            let first = after.split('-').next().expect("a start line");
            first.parse().expect("a number")
        };
        bundle
            .edges
            .iter()
            .map(|e| match &e.provenance {
                EdgeProvenance::AstCall { call_site_line } => (line(&e.from), *call_site_line),
                other => panic!("not a call: {other:?}"),
            })
            .collect()
    }

    const NOT_LISTED: &str =
        "1 call(s) from methods, or from functions hidden by another of the same name: not followed";

    #[test]
    fn callers_do_not_mistake_a_method_for_the_free_function_of_the_same_name() {
        let (_tmp, idx) = mini(
            "pub fn c() {}\npub struct S;\nimpl S { pub fn b(&self) { c(); } }\n\
             pub fn b() {}\npub fn a() { b(); }\n",
        );
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c"]);
        assert!(bundle.edges.is_empty(), "{:#?}", bundle.edges);
        assert_eq!(skips(&bundle), [NOT_LISTED]);
    }

    #[test]
    fn callers_tell_a_method_from_a_free_function_on_the_same_line() {
        let (_tmp, idx) = mini(
            "pub fn c() {}\npub struct S;\nimpl S { pub fn b(&self) { c(); } } pub fn b() {}\n",
        );
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c"]);
        assert_eq!(skips(&bundle), [NOT_LISTED]);
    }

    #[test]
    fn callers_do_not_mistake_a_trait_default_method_for_a_free_function() {
        let (_tmp, idx) = mini(
            "pub fn c() {}\npub fn b() {}\npub trait T { fn b(&self) { c(); } }\n\
             pub fn a() { b(); }\n",
        );
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c"]);
        assert_eq!(skips(&bundle), [NOT_LISTED]);
    }

    #[test]
    fn callers_do_not_mistake_a_nested_function_for_the_free_function_of_the_same_name() {
        for nested in [
            "pub fn outer() { fn b() { c(); } b(); }",
            "pub struct S;\nimpl S { pub fn m(&self) { fn b() { c(); } b(); } }",
        ] {
            // Whichever comes first in the file.
            for lib in [
                format!("pub fn c() {{}}\npub fn b() {{}}\n{nested}\n"),
                format!("pub fn c() {{}}\n{nested}\npub fn b() {{}}\n"),
            ] {
                let (_tmp, idx) = mini(&lib);
                let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
                assert_eq!(labels(&bundle), ["c"], "{lib}");
                assert_eq!(skips(&bundle), [NOT_LISTED], "{lib}");
            }
        }
    }

    #[test]
    fn callers_keep_the_free_function_when_a_homonym_makes_the_same_call() {
        let (_tmp, idx) = mini(
            "pub fn c() {}\npub fn b() {\n    c();\n}\npub struct S;\nimpl S {\n    pub fn b(&self) {\n        c();\n    }\n}\n",
        );
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c", "b"]);
        assert_eq!(calls(&bundle), [(2, 3)]);
        assert_eq!(skips(&bundle), [NOT_LISTED]);
    }

    #[test]
    fn callees_leave_out_the_calls_of_a_method_of_the_same_name() {
        let (_tmp, idx) = mini(
            "pub fn mine() {}\npub fn theirs() {}\npub fn b() { mine(); }\npub struct S;\n\
             impl S { pub fn b(&self) { theirs(); } }\npub fn o() { fn b() { theirs(); } b(); }\n",
        );
        let bundle = Walker::new(&idx).walk_from_free_fn(
            "mini::b",
            WalkStrategy::CalleesTransitive { max_depth: 3 },
            WalkBudget::default_generous(),
        );
        assert_eq!(labels(&bundle), ["b", "mine"]);
        assert_eq!(calls(&bundle), [(3, 3)]);
    }

    #[test]
    fn a_call_to_a_nested_function_does_not_reach_the_free_function_of_the_same_name() {
        let (_tmp, idx) = mini(
            "pub fn b() {}\npub fn outer() { fn b() {} b(); { b(); } }\npub fn a() { b(); }\n",
        );
        let generous = WalkBudget::default_generous();
        let bundle = callers(&idx, "mini::b", 3, generous);
        assert_eq!(labels(&bundle), ["b", "a"]);
        assert!(skips(&bundle).is_empty(), "{:?}", skips(&bundle));

        let callees = Walker::new(&idx).walk_from_free_fn(
            "mini::outer",
            WalkStrategy::CalleesTransitive { max_depth: 3 },
            generous,
        );
        assert_eq!(labels(&callees), ["outer"]);
        assert_eq!(callees.unresolved_count, 2);
    }

    #[test]
    fn a_nested_function_with_a_name_of_its_own_is_still_followed() {
        let (_tmp, idx) = mini("pub fn c() {}\npub fn outer() { fn n() { c(); } n(); }\n");
        let bundle = callers(&idx, "mini::c", 3, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c", "n", "outer"]);
    }

    #[test]
    fn callers_say_how_far_they_read_when_the_budget_runs_out_before_the_first_answer() {
        let (_tmp, idx) = build_index(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("crates/mini/src/lib.rs", CHAIN),
            ("crates/mini/src/one.rs", ""),
            ("crates/mini/src/two.rs", ""),
        ]);
        let mut bundle = callers(&idx, "mini::c", 0, WalkBudget::default_generous());
        bundle.walk_trace.clear();
        FILES_READ.with(|n| n.set(0));
        let stop = |_: &mut ContextBundle| FILES_READ.with(|n| n.get()) == 2;
        let walker = Walker::new(&idx);
        let table = walker.free_fn_calls_by_name("root", stop, &mut bundle);
        assert!(table.is_none());
        assert_eq!(
            skips(&bundle),
            ["calls read in 2 of 3 file(s): no caller looked up"]
        );
    }

    #[test]
    fn callers_count_what_was_left_when_the_node_budget_ran_out() {
        let (_tmp, idx) = mini(
            "pub fn c() {}\npub fn a() { c(); }\npub fn b() { c(); }\npub fn z() { a(); b(); }\n",
        );
        let budget = WalkBudget {
            max_nodes: 3,
            ..WalkBudget::default_generous()
        };
        let bundle = callers(&idx, "mini::c", 3, budget);
        assert_eq!(labels(&bundle), ["c", "a", "b"]);
        assert!(bundle.truncated);
        assert_eq!(
            skips(&bundle),
            ["2 function(s) reached when the budget ran out: their callers may be missing"]
        );
    }

    #[test]
    fn callers_keep_an_ambiguous_call_ambiguous() {
        // The index maps these three files to the crate root, and two of them
        // define `c`: the call in the third may reach either.
        let (_tmp, idx) = build_index(&[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("crates/mini/src/lib.rs", "pub fn c() {}\n"),
            ("crates/mini/src/main.rs", "pub fn c() {}\n"),
            ("crates/mini/src/mod.rs", "pub fn a() { c(); }\n"),
        ]);
        let bundle = callers(&idx, "mini::c", 1, WalkBudget::default_generous());
        assert_eq!(labels(&bundle), ["c", "a"]);
        let expected = ResolvedOrAmbiguous::Ambiguous {
            candidates: vec![
                "fn:mini::c@crates/mini/src/lib.rs#L1-L1".to_string(),
                "fn:mini::c@crates/mini/src/main.rs#L1-L1".to_string(),
            ],
        };
        let targets: Vec<_> = bundle.edges.iter().map(|e| &e.to).collect();
        assert_eq!(targets, [&expected]);
        let traced: Vec<_> = bundle
            .walk_trace
            .iter()
            .filter_map(|s| match &s.action {
                WalkAction::TraverseEdge { target } => Some(target),
                _ => None,
            })
            .collect();
        assert_eq!(traced, [&expected]);
        assert_eq!(bundle.unresolved_count, 1);
        assert_eq!(bundle.possible, [bundle.nodes[1].id()]);
    }

    #[test]
    fn callers_read_no_file_when_the_budget_or_the_depth_is_zero() {
        let (_tmp, idx) = mini(CHAIN);
        let generous = WalkBudget::default_generous();
        let no_time = WalkBudget {
            timeout: Duration::ZERO,
            ..generous
        };
        let no_node = WalkBudget {
            max_nodes: 1,
            ..generous
        };
        let no_edge = WalkBudget {
            max_edges: 0,
            ..generous
        };
        let stopped = "1 function(s) reached when the budget ran out: their callers may be missing";
        for (max_depth, budget, truncated, skip) in [
            (
                0,
                generous,
                false,
                "1 function(s) at max_depth=0: their own callers were not looked up",
            ),
            (3, no_time, true, stopped),
            (0, no_time, true, stopped),
            (3, no_node, true, stopped),
            (3, no_edge, true, stopped),
        ] {
            FILES_READ.with(|n| n.set(0));
            let bundle = callers(&idx, "mini::c", max_depth, budget);
            let case = format!("depth {max_depth}, {budget:?}");
            assert_eq!(FILES_READ.with(|n| n.get()), 0, "{case}");
            assert_eq!(labels(&bundle), ["c"], "{case}");
            assert_eq!(bundle.truncated, truncated, "{case}");
            assert_eq!(skips(&bundle), [skip], "{case}");
        }
    }

    #[test]
    fn callers_look_at_the_budget_inside_a_dense_file() {
        let calls = "c(); ".repeat(4 * CALLS_BETWEEN_CHECKS);
        let (_tmp, idx) = mini(&format!("pub fn c() {{}}\npub fn a() {{ {calls} }}\n"));
        let walker = Walker::new(&idx);
        // A clock that runs out at the nth look, so that no machine speed counts.
        for (allowed, asked, gives_a_table) in [(0, 1, false), (2, 3, false), (99, 4, true)] {
            let mut bundle = callers(&idx, "mini::c", 0, WalkBudget::default_generous());
            let before = bundle.walk_trace.len();
            let looks = std::cell::Cell::new(0);
            let stop = |_: &mut ContextBundle| {
                looks.set(looks.get() + 1);
                looks.get() > allowed
            };
            let table = walker.free_fn_calls_by_name("root", stop, &mut bundle);
            assert_eq!(looks.get(), asked, "{allowed} look(s) allowed");
            assert_eq!(table.is_some(), gives_a_table, "{allowed} look(s) allowed");
            let said: Vec<_> = bundle.walk_trace[before..]
                .iter()
                .map(|s| &s.action)
                .collect();
            let reason = "calls read in 0 of 1 file(s): no caller looked up".to_string();
            let expected = WalkAction::BudgetSkip { reason };
            assert_eq!(
                said,
                if gives_a_table {
                    vec![]
                } else {
                    vec![&expected]
                }
            );
        }
    }

    #[test]
    fn callers_transitive_unknown_root_returns_empty_bundle() {
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("crates/mini/src/lib.rs", "fn main() {}\n"),
        ];
        let (_tmp, idx) = build_index(files);
        let walker = Walker::new(&idx);
        let bundle = walker.walk_from_free_fn(
            "mini::no_such_fn",
            WalkStrategy::CallersTransitive { max_depth: 3 },
            WalkBudget::default_generous(),
        );
        assert!(bundle.nodes.is_empty());
        assert!(bundle.edges.is_empty());
        // Trace should record the reason.
        assert!(bundle
            .walk_trace
            .iter()
            .any(|s| matches!(&s.action, WalkAction::BudgetSkip { reason } if reason.contains("not found"))));
    }

    // ── Callees-transitive ─────────────────────────────────────────────

    #[test]
    fn callees_transitive_finds_direct_callee() {
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "crates/mini/src/lib.rs",
                r#"
pub fn helper() {}
pub fn caller() { helper(); }
"#,
            ),
        ];
        let (_tmp, idx) = build_index(files);
        let walker = Walker::new(&idx);
        let bundle = walker.walk_from_free_fn(
            "mini::caller",
            WalkStrategy::CalleesTransitive { max_depth: 2 },
            WalkBudget::default_generous(),
        );
        assert!(!bundle.truncated);
        assert!(
            bundle.edges.iter().any(
                |e| matches!(&e.to, ResolvedOrAmbiguous::Resolved { id } if id.contains("helper"))
            ),
            "no edge caller -> helper, edges: {:#?}",
            bundle.edges
        );
    }

    // ── Module siblings ────────────────────────────────────────────────

    #[test]
    fn siblings_enumerates_same_module_free_fns() {
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "crates/mini/src/lib.rs",
                r#"
pub fn alpha() {}
pub fn beta() {}
pub fn gamma() {}
"#,
            ),
        ];
        let (_tmp, idx) = build_index(files);
        let walker = Walker::new(&idx);
        let bundle = walker.walk_from_free_fn(
            "mini::alpha",
            WalkStrategy::ModuleSiblings,
            WalkBudget::default_generous(),
        );
        // Should have root + beta + gamma, alpha itself skipped from sibling output.
        let has_beta = bundle.nodes.iter().any(|n| n.meta().label == "beta");
        let has_gamma = bundle.nodes.iter().any(|n| n.meta().label == "gamma");
        assert!(has_beta, "beta sibling missing: {:#?}", bundle.nodes);
        assert!(has_gamma, "gamma sibling missing: {:#?}", bundle.nodes);
        // Sibling edges carry the right provenance
        assert!(bundle
            .edges
            .iter()
            .all(|e| matches!(&e.provenance, EdgeProvenance::Sibling { .. })));
    }

    // ── Budget enforcement ─────────────────────────────────────────────

    #[test]
    fn budget_truncation_flags_bundle() {
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "crates/mini/src/lib.rs",
                r#"
pub fn alpha() {}
pub fn beta() {}
pub fn gamma() {}
pub fn delta() {}
pub fn epsilon() {}
"#,
            ),
        ];
        let (_tmp, idx) = build_index(files);
        let walker = Walker::new(&idx);
        let budget = WalkBudget {
            max_nodes: 2,
            max_edges: 10,
            timeout: Duration::from_secs(10),
        };
        let bundle = walker.walk_from_free_fn("mini::alpha", WalkStrategy::ModuleSiblings, budget);
        assert!(bundle.truncated, "expected truncated bundle");
        // Trace should contain a Truncated step
        assert!(bundle
            .walk_trace
            .iter()
            .any(|s| matches!(&s.action, WalkAction::Truncated { .. })));
    }

    // ── Git co-change ──────────────────────────────────────────────────

    #[test]
    fn cochange_without_git_repo_returns_budget_skip() {
        // Build an index over a tempdir that is NOT a git repo.
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("crates/mini/src/lib.rs", "pub fn target() {}\n"),
        ];
        let (_tmp, idx) = build_index(files);
        let walker = Walker::new(&idx);
        let bundle = walker.walk_from_free_fn(
            "mini::target",
            WalkStrategy::GitCochange {
                min_commits_shared: 1,
            },
            WalkBudget::default_generous(),
        );
        // No edges, but a trace step explaining why
        assert!(bundle.edges.is_empty());
        assert!(bundle.walk_trace.iter().any(
            |s| matches!(&s.action, WalkAction::BudgetSkip { reason } if reason.contains("git2"))
        ));
    }

    #[test]
    fn cochange_with_real_git_repo_detects_cochanges() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();

        // Initialize a real git repo and stage fixture files.
        let repo = git2::Repository::init(root).expect("git init");
        let files = &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/mini\"]\n"),
            (
                "crates/mini/Cargo.toml",
                "[package]\nname = \"mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            ("crates/mini/src/lib.rs", "pub fn target() {}\n"),
            ("crates/mini/src/other.rs", "pub fn other() {}\n"),
        ];
        write_fixture(root, files);

        // Programmatic commit 1: initial add of everything.
        let mut sig = git2::Signature::now("test", "test@test").expect("sig");
        let mut idx_git = repo.index().expect("index");
        idx_git
            .add_all(["."].iter(), git2::IndexAddOption::DEFAULT, None)
            .expect("add_all");
        idx_git.write().expect("write index");
        let tree_id = idx_git.write_tree().expect("write_tree");
        let tree = repo.find_tree(tree_id).expect("find_tree");
        let commit_1 = repo
            .commit(Some("HEAD"), &sig, &sig, "initial", &tree, &[])
            .expect("commit");

        // Commit 2: modify both files together.
        fs::write(
            root.join("crates/mini/src/lib.rs"),
            "pub fn target() { let _ = 1; }\n",
        )
        .unwrap();
        fs::write(
            root.join("crates/mini/src/other.rs"),
            "pub fn other() { let _ = 2; }\n",
        )
        .unwrap();
        sig = git2::Signature::now("test", "test@test").expect("sig");
        let mut idx_git = repo.index().expect("index");
        idx_git
            .add_all(["."].iter(), git2::IndexAddOption::DEFAULT, None)
            .expect("add_all");
        idx_git.write().expect("write index");
        let tree_id = idx_git.write_tree().expect("write_tree");
        let tree = repo.find_tree(tree_id).expect("find_tree");
        let parent = repo.find_commit(commit_1).expect("parent");
        repo.commit(Some("HEAD"), &sig, &sig, "co-change", &tree, &[&parent])
            .expect("commit");

        let idx = ProjectIndex::build(root).expect("build");
        let walker = Walker::new(&idx);
        let bundle = walker.walk_from_free_fn(
            "mini::target",
            WalkStrategy::GitCochange {
                min_commits_shared: 1,
            },
            WalkBudget::default_generous(),
        );

        // At least one co-change edge
        let has_cochange_edge = bundle.edges.iter().any(|e| {
            matches!(
                e.provenance,
                EdgeProvenance::GitCochange { commits_shared: n, .. } if n >= 1
            )
        });
        assert!(
            has_cochange_edge,
            "expected co-change edge to other.rs, edges: {:#?}",
            bundle.edges
        );
    }
}
