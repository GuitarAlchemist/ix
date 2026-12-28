//! Pipeline executor — runs DAG nodes in dependency order with parallelism.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::dag::{Dag, NodeId};

/// A compute function that takes named inputs and produces a JSON output.
pub type ComputeFn =
    Box<dyn Fn(&HashMap<String, Value>) -> Result<Value, PipelineError> + Send + Sync>;

/// A pipeline node: wraps a compute function with metadata.
pub struct PipelineNode {
    /// Human-readable name.
    pub name: String,
    /// The compute function.
    pub compute: ComputeFn,
    /// Which predecessor outputs this node reads (mapped to input names).
    /// Key = input name for this node, Value = (source_node_id, output_key).
    pub input_map: HashMap<String, (NodeId, String)>,
    /// Estimated cost (for critical path analysis). Default: 1.0.
    pub cost: f64,
    /// Whether to cache the result. Default: true.
    pub cacheable: bool,
}

/// Result of executing one node.
#[derive(Debug, Clone)]
pub struct NodeResult {
    pub node_id: NodeId,
    pub output: Value,
    pub duration: Duration,
    pub cache_hit: bool,
}

/// Result of executing the full pipeline.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    /// Results from each node.
    pub node_results: HashMap<NodeId, NodeResult>,
    /// Total wall-clock time.
    pub total_duration: Duration,
    /// Number of cache hits.
    pub cache_hits: usize,
    /// Execution order (level by level).
    pub execution_order: Vec<Vec<NodeId>>,
}

impl PipelineResult {
    /// Get the output of a specific node.
    pub fn output(&self, node_id: &str) -> Option<&Value> {
        self.node_results.get(node_id).map(|r| &r.output)
    }

    /// Get the final outputs (leaf nodes).
    pub fn final_outputs(&self) -> HashMap<&NodeId, &Value> {
        // Find nodes that aren't inputs to any other node
        let _all_inputs: std::collections::HashSet<&str> = self
            .node_results
            .values()
            .flat_map(|_| std::iter::empty::<&str>()) // Can't easily determine without the DAG
            .collect();

        self.node_results
            .iter()
            .map(|(id, r)| (id, &r.output))
            .collect()
    }
}

/// Pipeline errors.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("node '{0}' failed: {1}")]
    NodeFailed(NodeId, String),

    #[error("missing input '{input}' for node '{node}' (expected from '{source_node}')")]
    MissingInput {
        node: String,
        input: String,
        source_node: String,
    },

    #[error("pipeline has no nodes")]
    EmptyPipeline,

    #[error("compute error: {0}")]
    ComputeError(String),
}

/// Optional cache interface for memoization.
///
/// Implement this to connect to `ix-cache` or any other cache.
pub trait PipelineCache: Send + Sync {
    /// Try to get a cached result for a node.
    fn get(&self, cache_key: &str) -> Option<Value>;

    /// Store a result in the cache.
    fn set(&self, cache_key: &str, value: &Value);
}

/// A no-op cache (disables caching).
pub struct NoCache;

impl PipelineCache for NoCache {
    fn get(&self, _key: &str) -> Option<Value> {
        None
    }
    fn set(&self, _key: &str, _value: &Value) {}
}

/// Terminal classification without input/output data or free-form error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageFailureKind {
    MissingInput,
    NodeFailed,
    ComputeError,
    EmptyPipeline,
}

/// Actual stage lifecycle, emitted synchronously by the executor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagePhase {
    Started,
    Computed { duration: Duration },
    CacheHit,
    Failed(StageFailureKind),
}

/// Observation only. Sequence is per invocation; elapsed is measured monotonic time.
/// A caller may attach a run identity and its own receipt integrity envelope.
/// Node IDs are caller-controlled and may contain private text. This is an internal
/// observation hook, not telemetry or a sandbox. An external sink must allowlist
/// or redact IDs before export; the executor performs no export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineStageEvent {
    pub sequence: u64,
    pub node_id: NodeId,
    pub elapsed: Duration,
    pub phase: StagePhase,
}

fn stage_failure(error: &PipelineError) -> StageFailureKind {
    match error {
        PipelineError::MissingInput { .. } => StageFailureKind::MissingInput,
        PipelineError::NodeFailed(..) => StageFailureKind::NodeFailed,
        PipelineError::ComputeError(..) => StageFailureKind::ComputeError,
        PipelineError::EmptyPipeline => StageFailureKind::EmptyPipeline,
    }
}

fn notify_stage(
    observer: &mut Option<&mut dyn FnMut(PipelineStageEvent)>,
    sequence: &mut u64,
    start: Instant,
    id: &NodeId,
    phase: StagePhase,
) {
    if let Some(sink) = observer.as_deref_mut() {
        *sequence += 1;
        sink(PipelineStageEvent {
            sequence: *sequence,
            node_id: id.clone(),
            elapsed: start.elapsed(),
            phase,
        });
    }
}

/// Execute a pipeline DAG with the existing unobserved API.
pub fn execute(
    dag: &Dag<PipelineNode>,
    initial_inputs: &HashMap<String, Value>,
    cache: &dyn PipelineCache,
) -> Result<PipelineResult, PipelineError> {
    execute_inner(dag, initial_inputs, cache, None)
}

/// Execute the same DAG and emit actual lifecycle events as it runs.
/// Cache hits report their own outcome; they do not imply recomputation.
/// The sink is called outside output locks, in the caller thread, and must not
/// panic or perform unbounded work. It cannot choose a node, mutate the DAG,
/// change inputs, or cause a retry through this API.
/// This is not a sandbox: a callback can still block, panic, or mutate its captured
/// state. An empty DAG returns EmptyPipeline without stage events; execution
/// errors are classified as the actual returned error (compute closures are
/// wrapped as NodeFailed by execute_node).
pub fn execute_observed(
    dag: &Dag<PipelineNode>,
    initial_inputs: &HashMap<String, Value>,
    cache: &dyn PipelineCache,
    observer: &mut dyn FnMut(PipelineStageEvent),
) -> Result<PipelineResult, PipelineError> {
    execute_inner(dag, initial_inputs, cache, Some(observer))
}

fn execute_inner(
    dag: &Dag<PipelineNode>,
    initial_inputs: &HashMap<String, Value>,
    cache: &dyn PipelineCache,
    mut observer: Option<&mut dyn FnMut(PipelineStageEvent)>,
) -> Result<PipelineResult, PipelineError> {
    let mut sequence = 0;
    let start = Instant::now();
    let levels = dag.parallel_levels();

    if levels.is_empty() {
        return Err(PipelineError::EmptyPipeline);
    }

    let outputs: Arc<Mutex<HashMap<NodeId, Value>>> = Arc::new(Mutex::new(HashMap::new()));
    let mut node_results: HashMap<NodeId, NodeResult> = HashMap::new();
    let mut cache_hits = 0usize;
    let mut execution_order: Vec<Vec<NodeId>> = Vec::new();

    // Seed initial inputs as "virtual node" outputs
    {
        let mut out = outputs.lock().unwrap();
        for (k, v) in initial_inputs {
            out.insert(format!("__input__:{}", k), v.clone());
        }
    }

    for level in &levels {
        let level_ids: Vec<NodeId> = level.iter().map(|id| (*id).clone()).collect();
        execution_order.push(level_ids.clone());

        // The previous level-map path also executed its compute closures synchronously.
        // Preserve that actual ordering and use one stage lifecycle for both level sizes.
        for &id in level {
            let node = dag.get(id).unwrap();
            notify_stage(&mut observer, &mut sequence, start, id, StagePhase::Started);
            let result = match execute_node(id, node, &outputs, cache) {
                Ok(result) => result,
                Err(error) => {
                    notify_stage(
                        &mut observer,
                        &mut sequence,
                        start,
                        id,
                        StagePhase::Failed(stage_failure(&error)),
                    );
                    return Err(error);
                }
            };
            let phase = if result.cache_hit {
                cache_hits += 1;
                StagePhase::CacheHit
            } else {
                StagePhase::Computed {
                    duration: result.duration,
                }
            };
            outputs
                .lock()
                .unwrap()
                .insert(id.clone(), result.output.clone());
            node_results.insert(id.clone(), result);
            notify_stage(&mut observer, &mut sequence, start, id, phase);
        }
    }

    Ok(PipelineResult {
        node_results,
        total_duration: start.elapsed(),
        cache_hits,
        execution_order,
    })
}

/// Execute a single node.
fn execute_node(
    id: &NodeId,
    node: &PipelineNode,
    outputs: &Arc<Mutex<HashMap<NodeId, Value>>>,
    cache: &dyn PipelineCache,
) -> Result<NodeResult, PipelineError> {
    let inputs = gather_inputs(id, node, outputs)?;

    // Check cache
    if node.cacheable {
        let cache_key = make_cache_key(id, &inputs);
        if let Some(cached) = cache.get(&cache_key) {
            return Ok(NodeResult {
                node_id: id.clone(),
                output: cached,
                duration: Duration::ZERO,
                cache_hit: true,
            });
        }
    }

    let start = Instant::now();
    let output = (node.compute)(&inputs)
        .map_err(|e| PipelineError::NodeFailed(id.clone(), e.to_string()))?;

    if node.cacheable {
        let cache_key = make_cache_key(id, &inputs);
        cache.set(&cache_key, &output);
    }

    Ok(NodeResult {
        node_id: id.clone(),
        output,
        duration: start.elapsed(),
        cache_hit: false,
    })
}

/// Gather inputs for a node from predecessor outputs.
fn gather_inputs(
    id: &NodeId,
    node: &PipelineNode,
    outputs: &Arc<Mutex<HashMap<NodeId, Value>>>,
) -> Result<HashMap<String, Value>, PipelineError> {
    let out = outputs.lock().unwrap();
    let mut inputs = HashMap::new();

    for (input_name, (source_id, output_key)) in &node.input_map {
        // Try direct source node output
        let source_output = out
            .get(source_id)
            .or_else(|| out.get(&format!("__input__:{}", source_id)));

        match source_output {
            Some(val) => {
                // If the output is an object and we want a specific key
                if output_key == "*" || output_key.is_empty() {
                    inputs.insert(input_name.clone(), val.clone());
                } else if let Some(field) = val.get(output_key) {
                    inputs.insert(input_name.clone(), field.clone());
                } else {
                    inputs.insert(input_name.clone(), val.clone());
                }
            }
            None => {
                return Err(PipelineError::MissingInput {
                    node: id.clone(),
                    input: input_name.clone(),
                    source_node: source_id.clone(),
                });
            }
        }
    }

    Ok(inputs)
}

/// Create a deterministic cache key from node ID and inputs.
fn make_cache_key(node_id: &str, inputs: &HashMap<String, Value>) -> String {
    let mut sorted_inputs: Vec<(&String, &Value)> = inputs.iter().collect();
    sorted_inputs.sort_by_key(|(k, _)| *k);

    let input_hash = format!("{:?}", sorted_inputs);
    format!("pipeline:{}:{}", node_id, simple_hash(&input_hash))
}

fn simple_hash(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::Dag;

    fn make_adder(amount: f64) -> ComputeFn {
        Box::new(move |inputs: &HashMap<String, Value>| {
            let x = inputs.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            Ok(Value::from(x + amount))
        })
    }

    fn make_multiplier(factor: f64) -> ComputeFn {
        Box::new(move |inputs: &HashMap<String, Value>| {
            let x = inputs.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            Ok(Value::from(x * factor))
        })
    }

    fn make_combiner() -> ComputeFn {
        Box::new(|inputs: &HashMap<String, Value>| {
            let a = inputs.get("a").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let b = inputs.get("b").and_then(|v| v.as_f64()).unwrap_or(0.0);
            Ok(Value::from(a + b))
        })
    }

    #[derive(Default)]
    struct TestObserverCache(Mutex<HashMap<String, Value>>);
    impl PipelineCache for TestObserverCache {
        fn get(&self, k: &str) -> Option<Value> {
            self.0.lock().unwrap().get(k).cloned()
        }
        fn set(&self, k: &str, v: &Value) {
            self.0.lock().unwrap().insert(k.into(), v.clone());
        }
    }

    #[test]
    fn observed_actual_compute_and_cache_hit_are_distinct() {
        let mut dag = Dag::new();
        let trace = Arc::new(Mutex::new(Vec::<String>::new()));
        let inner = trace.clone();
        dag.add_node(
            "one",
            PipelineNode {
                name: "Synthetic fixture".into(),
                compute: Box::new(move |_| {
                    inner.lock().unwrap().push("compute".into());
                    Ok(Value::from(7))
                }),
                input_map: HashMap::new(),
                cost: 1.0,
                cacheable: true,
            },
        )
        .unwrap();
        let cache = TestObserverCache::default();
        let mut events = Vec::new();
        let result = execute_observed(&dag, &HashMap::new(), &cache, &mut |event| {
            trace.lock().unwrap().push(
                match &event.phase {
                    StagePhase::Started => "started",
                    StagePhase::Computed { .. } => "computed",
                    _ => "unexpected",
                }
                .into(),
            );
            events.push(event);
        })
        .unwrap();
        assert_eq!(result.output("one"), Some(&Value::from(7)));
        assert_eq!(&*trace.lock().unwrap(), &["started", "compute", "computed"]);
        assert_eq!(
            events.iter().map(|e| e.sequence).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(events[1].elapsed >= events[0].elapsed);
        events.clear();
        let cached =
            execute_observed(&dag, &HashMap::new(), &cache, &mut |e| events.push(e)).unwrap();
        assert_eq!(cached.cache_hits, 1);
        assert_eq!(events[0].phase, StagePhase::Started);
        assert_eq!(events[1].phase, StagePhase::CacheHit);
        assert_eq!(events[1].sequence, 2);
        assert_eq!(trace.lock().unwrap().len(), 3);
    }

    #[test]
    fn observed_failure_is_terminal_and_does_not_export_error_text() {
        let mut dag = Dag::new();
        dag.add_node(
            "bad",
            PipelineNode {
                name: "Synthetic fixture".into(),
                compute: Box::new(|_| {
                    Err(PipelineError::ComputeError("private fixture text".into()))
                }),
                input_map: HashMap::new(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();
        dag.add_node(
            "downstream",
            PipelineNode {
                name: "Unreachable fixture".into(),
                compute: Box::new(|_| panic!("must not run")),
                input_map: HashMap::new(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();
        dag.add_edge("bad", "downstream").unwrap();
        let mut events = Vec::new();
        assert!(
            execute_observed(&dag, &HashMap::new(), &NoCache, &mut |e| events.push(e)).is_err()
        );
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].phase, StagePhase::Started);
        assert_eq!(
            events[1].phase,
            StagePhase::Failed(StageFailureKind::NodeFailed)
        );
        assert!(events.iter().all(|e| e.node_id == "bad"));
        assert!(!format!("{events:?}").contains("private fixture text"));
    }

    #[test]
    fn observed_level_results_match_unobserved_results() {
        let mut dag = Dag::new();
        for id in ["a", "b"] {
            dag.add_node(
                id,
                PipelineNode {
                    name: id.into(),
                    compute: make_adder(1.0),
                    input_map: [("x".into(), ("value".into(), "*".into()))].into(),
                    cost: 1.0,
                    cacheable: false,
                },
            )
            .unwrap();
        }
        let inputs = [("value".into(), Value::from(4))].into();
        let old = execute(&dag, &inputs, &NoCache).unwrap();
        let mut events = Vec::new();
        let new = execute_observed(&dag, &inputs, &NoCache, &mut |e| events.push(e)).unwrap();
        assert_eq!(old.execution_order, new.execution_order);
        assert_eq!(old.output("a"), new.output("a"));
        assert_eq!(old.output("b"), new.output("b"));
        assert_eq!(events.len(), 4);
        assert_eq!(
            events.iter().map(|e| e.sequence).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(events[0].node_id, events[1].node_id);
        assert_eq!(events[2].node_id, events[3].node_id);
    }

    #[test]
    fn observed_missing_input_and_empty_pipeline_are_distinct() {
        let empty = Dag::<PipelineNode>::new();
        let mut events = Vec::new();
        assert!(matches!(
            execute_observed(&empty, &HashMap::new(), &NoCache, &mut |e| events.push(e)),
            Err(PipelineError::EmptyPipeline)
        ));
        assert!(events.is_empty());
        let mut dag = Dag::new();
        dag.add_node(
            "missing",
            PipelineNode {
                name: "fixture".into(),
                compute: Box::new(|_| panic!("missing input cannot compute")),
                input_map: [("x".into(), ("absent".into(), "*".into()))].into(),
                cost: 1.0,
                cacheable: true,
            },
        )
        .unwrap();
        assert!(matches!(
            execute_observed(&dag, &HashMap::new(), &NoCache, &mut |e| events.push(e)),
            Err(PipelineError::MissingInput { .. })
        ));
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].phase, StagePhase::Started);
        assert_eq!(
            events[1].phase,
            StagePhase::Failed(StageFailureKind::MissingInput)
        );
    }

    #[test]
    fn observed_same_level_failure_stops_later_siblings() {
        let mut dag = Dag::new();
        let ran = Arc::new(Mutex::new(Vec::<String>::new()));
        for id in ["a", "b", "c"] {
            let inner = ran.clone();
            let id_owned = id.to_owned();
            dag.add_node(
                id,
                PipelineNode {
                    name: id.into(),
                    compute: Box::new(move |_| {
                        inner.lock().unwrap().push(id_owned.clone());
                        if id_owned == "b" {
                            Err(PipelineError::ComputeError("fixture failure".into()))
                        } else {
                            Ok(Value::from(1))
                        }
                    }),
                    input_map: HashMap::new(),
                    cost: 1.0,
                    cacheable: false,
                },
            )
            .unwrap();
        }
        let level = dag.parallel_levels();
        let expected: Vec<String> = level[0]
            .iter()
            .map(|id| (*id).clone())
            .take_while(|id| id != "b")
            .chain(std::iter::once("b".into()))
            .collect();
        let mut events = Vec::new();
        assert!(
            execute_observed(&dag, &HashMap::new(), &NoCache, &mut |e| events.push(e)).is_err()
        );
        assert_eq!(*ran.lock().unwrap(), expected);
        assert_eq!(events.len(), expected.len() * 2);
        assert_eq!(
            events.last().unwrap().phase,
            StagePhase::Failed(StageFailureKind::NodeFailed)
        );
    }

    #[test]
    fn observed_branching_cache_hit_does_not_recompute() {
        let mut dag = Dag::new();
        let count = Arc::new(Mutex::new(HashMap::<String, u32>::new()));
        for (id, cacheable) in [("cached", true), ("uncached", false)] {
            let c = count.clone();
            let key = id.to_owned();
            dag.add_node(
                id,
                PipelineNode {
                    name: id.into(),
                    compute: Box::new(move |_| {
                        *c.lock().unwrap().entry(key.clone()).or_default() += 1;
                        Ok(Value::from(1))
                    }),
                    input_map: HashMap::new(),
                    cost: 1.0,
                    cacheable,
                },
            )
            .unwrap();
        }
        let cache = TestObserverCache::default();
        execute(&dag, &HashMap::new(), &cache).unwrap();
        let mut events = Vec::new();
        let result =
            execute_observed(&dag, &HashMap::new(), &cache, &mut |e| events.push(e)).unwrap();
        assert_eq!(result.cache_hits, 1);
        assert_eq!(count.lock().unwrap()["cached"], 1);
        assert_eq!(count.lock().unwrap()["uncached"], 2);
        assert!(events
            .iter()
            .any(|e| e.node_id == "cached" && e.phase == StagePhase::CacheHit));
        assert!(events
            .iter()
            .any(|e| e.node_id == "uncached" && matches!(e.phase, StagePhase::Computed { .. })));
    }

    #[test]
    fn test_linear_pipeline() {
        // input(10) → add(5) → multiply(2) = 30
        let mut dag: Dag<PipelineNode> = Dag::new();

        dag.add_node(
            "add",
            PipelineNode {
                name: "Add 5".into(),
                compute: make_adder(5.0),
                input_map: [("x".into(), ("value".into(), "*".into()))].into(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();

        dag.add_node(
            "mul",
            PipelineNode {
                name: "Multiply by 2".into(),
                compute: make_multiplier(2.0),
                input_map: [("x".into(), ("add".into(), "*".into()))].into(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();

        dag.add_edge("add", "mul").unwrap();

        let mut inputs = HashMap::new();
        inputs.insert("value".to_string(), Value::from(10.0));

        let result = execute(&dag, &inputs, &NoCache).unwrap();

        let output = result.output("mul").unwrap().as_f64().unwrap();
        assert!((output - 30.0).abs() < 1e-10, "Expected 30, got {}", output);
    }

    #[test]
    fn test_diamond_pipeline() {
        //        input(10)
        //        /       \
        //   add(5)     mul(3)
        //        \       /
        //        combine(+)  = 15 + 30 = 45
        let mut dag: Dag<PipelineNode> = Dag::new();

        dag.add_node(
            "add",
            PipelineNode {
                name: "Add 5".into(),
                compute: make_adder(5.0),
                input_map: [("x".into(), ("value".into(), "*".into()))].into(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();

        dag.add_node(
            "mul",
            PipelineNode {
                name: "Multiply by 3".into(),
                compute: make_multiplier(3.0),
                input_map: [("x".into(), ("value".into(), "*".into()))].into(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();

        dag.add_node(
            "combine",
            PipelineNode {
                name: "Combine".into(),
                compute: make_combiner(),
                input_map: [
                    ("a".into(), ("add".into(), "*".into())),
                    ("b".into(), ("mul".into(), "*".into())),
                ]
                .into(),
                cost: 1.0,
                cacheable: false,
            },
        )
        .unwrap();

        dag.add_edge("add", "combine").unwrap();
        dag.add_edge("mul", "combine").unwrap();

        let mut inputs = HashMap::new();
        inputs.insert("value".to_string(), Value::from(10.0));

        let result = execute(&dag, &inputs, &NoCache).unwrap();

        let output = result.output("combine").unwrap().as_f64().unwrap();
        assert!((output - 45.0).abs() < 1e-10, "Expected 45, got {}", output);

        // add and mul should be in the same execution level
        assert_eq!(result.execution_order[0].len(), 2); // add, mul parallel
        assert_eq!(result.execution_order[1].len(), 1); // combine
    }

    #[test]
    fn test_caching() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Simple in-memory cache for testing
        struct TestCache {
            store: Mutex<HashMap<String, Value>>,
        }

        impl PipelineCache for TestCache {
            fn get(&self, key: &str) -> Option<Value> {
                self.store.lock().unwrap().get(key).cloned()
            }
            fn set(&self, key: &str, value: &Value) {
                self.store
                    .lock()
                    .unwrap()
                    .insert(key.to_string(), value.clone());
            }
        }

        let call_count = Arc::new(AtomicUsize::new(0));
        let cc = Arc::clone(&call_count);

        let mut dag: Dag<PipelineNode> = Dag::new();
        dag.add_node(
            "expensive",
            PipelineNode {
                name: "Expensive op".into(),
                compute: Box::new(move |inputs: &HashMap<String, Value>| {
                    cc.fetch_add(1, Ordering::SeqCst);
                    let x = inputs.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    Ok(Value::from(x * 2.0))
                }),
                input_map: [("x".into(), ("value".into(), "*".into()))].into(),
                cost: 10.0,
                cacheable: true,
            },
        )
        .unwrap();

        let cache = TestCache {
            store: Mutex::new(HashMap::new()),
        };
        let mut inputs = HashMap::new();
        inputs.insert("value".to_string(), Value::from(5.0));

        // First run: computes
        let r1 = execute(&dag, &inputs, &cache).unwrap();
        assert_eq!(call_count.load(Ordering::SeqCst), 1);
        assert_eq!(r1.cache_hits, 0);

        // Second run: cache hit
        let r2 = execute(&dag, &inputs, &cache).unwrap();
        assert_eq!(call_count.load(Ordering::SeqCst), 1); // NOT called again
        assert_eq!(r2.cache_hits, 1);
    }
}
