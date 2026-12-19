#![allow(dead_code)]
#[path = "src/astar.rs"]
mod astar;
#[path = "src/qstar.rs"]
mod qstar;

use astar::SearchState;
use qstar::{qstar_search, TabularQ};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Node { S, A, B, C, G }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct State { graph: u8, node: Node }

fn edges(graph: u8, u: Node) -> &'static [(Node, u32)] {
    use Node::*;
    match (graph, u) {
        (4, S) => &[(A, 3), (B, 1)],
        (4, B) => &[(A, 1)],
        (5, S) => &[(A, 4), (B, 1)],
        (5, B) => &[(C, 1)],
        (5, C) => &[(A, 1)],
        (_, A) => &[(G, 3)],
        _ => &[],
    }
}

impl SearchState for State {
    type Action = Node;
    fn successors(&self) -> Vec<(Node, Self, f64)> {
        edges(self.graph, self.node).iter()
            .map(|&(node, cost)| (node, State { node, ..*self }, f64::from(cost)))
            .collect()
    }
    fn is_goal(&self) -> bool { self.node == Node::G }
}

fn heuristic(graph: u8, node: Node) -> u32 {
    use Node::*;
    match (graph, node) {
        (_, A) => 3, (4, B) => 4, (5, B) => 5, (5, C) => 4, _ => 0,
    }
}

// Exact for these acyclic fixtures, independent of Q*'s heap and predecessor map.
fn exhaustive_cost(graph: u8, u: Node) -> Option<u32> {
    if u == Node::G { return Some(0); }
    edges(graph, u).iter().filter_map(|&(v, w)| exhaustive_cost(graph, v).map(|c| c + w)).min()
}

fn check(graph: u8) -> (f64, u32, u32) {
    use Node::*;
    let mut q = TabularQ::new(0.0);
    for u in [S, A, B, C, G] {
        if graph == 4 && u == C { continue; }
        let h = heuristic(graph, u);
        assert!(h <= exhaustive_cost(graph, u).unwrap());
        for &(v, w) in edges(graph, u) { assert!(h <= w + heuristic(graph, v)); }
        q.set(State { graph, node: u }, f64::from(h));
    }
    let out = qstar_search(State { graph, node: S }, &q).unwrap();
    assert_eq!(out.path.first().unwrap().node, S);
    assert_eq!(out.path.last().unwrap().node, G);
    assert_eq!(out.actions.len() + 1, out.path.len());
    let path_cost: u32 = out.path.windows(2).zip(&out.actions).map(|(pair, action)| {
        assert_eq!(*action, pair[1].node);
        edges(graph, pair[0].node).iter().find(|&&(v, _)| v == *action).unwrap().1
    }).sum();
    let optimum = exhaustive_cost(graph, S).unwrap();
    println!("graph={graph} path={:?} reported={} path_cost={path_cost} optimum={optimum}",
        out.path.iter().map(|s| s.node).collect::<Vec<_>>(), out.cost);
    (out.cost, path_cost, optimum)
}

#[test]
fn four_node_reported_cost_matches_path() {
    let (reported, path, optimum) = check(4);
    assert_eq!(path, optimum);
    assert_eq!(reported, f64::from(path), "reported cost disagrees with the returned path");
}

#[test]
fn five_node_weight_one_finds_optimum() {
    let (reported, path, optimum) = check(5);
    assert_eq!(reported, f64::from(path));
    assert_eq!(path, optimum, "weight=1 exceeds the exhaustive optimum");
}
