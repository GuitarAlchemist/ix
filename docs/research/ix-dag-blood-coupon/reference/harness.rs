// Source-only independent harness; the original Dag module is prepared from exact public pin.
mod dag;
use dag::{Dag, DagError};
use std::hint::black_box;
use std::time::Instant;

const IDS: [&str; 4] = ["a", "b", "c", "unknown"];
const EDGES: [(usize, usize); 6] = [(0,1),(0,2),(1,0),(1,2),(2,0),(2,1)];
const ORDERS: [[usize;3];6] = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];

fn rows<const N: usize>(text: &str) -> Vec<[u64; N]> {
    text.lines().map(|line| {
        let xs: Vec<u64> = line.split(',').map(|s|s.parse().unwrap()).collect();
        xs.try_into().unwrap()
    }).collect()
}
fn transition_rows() -> Vec<[u64;6]> { rows(include_str!("../transitions.csv")) }
fn topo_rows() -> Vec<[u64;3]> { rows(include_str!("../topological.csv")) }

fn graph(mask: u64, order: usize) -> Dag<()> {
    let mut d=Dag::new();
    for i in ORDERS[order] { d.add_node(IDS[i],()).unwrap(); }
    for (j,(a,b)) in EDGES.into_iter().enumerate() {
        if mask&(1<<j)!=0 { d.add_edge(IDS[a],IDS[b]).unwrap(); }
    }
    d
}

fn adjacency(d: &Dag<()>) -> u64 {
    let mut out: u64=0;
    for (i,(a,b)) in EDGES.into_iter().enumerate() {
        let succ=d.successors(IDS[a]).iter().any(|x| x.as_str()==IDS[b]);
        let pred=d.predecessors(IDS[b]).iter().any(|x| x.as_str()==IDS[a]);
        assert_eq!(succ,pred,"forward/reverse adjacency mismatch");
        if succ { out|=1<<i; }
    }
    assert_eq!(d.edge_count(),out.count_ones() as usize);
    out
}

fn error_code(r: Result<(), DagError>, a: usize, b: usize) -> u64 {
    match r {
        Ok(()) => 0,
        Err(DagError::SelfLoop(id)) => {assert_eq!(id,IDS[a]);1},
        Err(DagError::NodeNotFound(id)) => {
            if id==IDS[a] {2} else {assert_eq!(id,IDS[b]);3}
        },
        Err(DagError::CycleDetected(from,to)) => {assert_eq!((from.as_str(),to.as_str()),(IDS[a],IDS[b]));4},
        Err(other) => panic!("unexpected error variant: {other:?}"),
    }
}

fn topo_code(d: &Dag<()>) -> u64 {
    let ids=d.topological_sort();
    assert_eq!(ids.len(),3);
    ids.iter().fold(0,|sum,id|sum*4+IDS.iter().position(|&s|s==id.as_str()).unwrap() as u64)
}

fn transition(case: [u64;6], order: usize) -> (u64,u64,bool) {
    let [mask,a,b,_,_,_]=case;
    let (a,b)=(a as usize,b as usize);
    let mut d=graph(mask,order);
    let has=d.has_path(IDS[a],IDS[b]);
    let code=error_code(d.add_edge(IDS[a],IDS[b]),a,b);
    let actual=adjacency(&d);
    assert_eq!(d.node_count(),3);
    assert_eq!(d.node_ids().iter().map(|s|s.as_str()).collect::<Vec<_>>(),ORDERS[order].map(|i|IDS[i]));
    (code,actual,has)
}

#[test]
fn same_400_proposals_all_six_orders() {
    let all=transition_rows();
    assert_eq!(all.len(),400);
    for row in all {
        for order in 0..6 { assert_eq!(transition(row,order),(row[3],row[4],row[5]!=0),"{row:?}, order={order}"); }
    }
}

#[test]
fn same_150_topological_schedules() {
    let all=topo_rows();
    assert_eq!(all.len(),150);
    for [mask,order,want] in all { assert_eq!(topo_code(&graph(mask,order as usize)),want); }
}

#[test]
fn duplicate_node_id_rejected_without_mutation() {
    for order in 0..6 {
        let mut d=graph(0,order);
        for id in &IDS[..3] { assert!(matches!(d.add_node(*id,()),Err(DagError::DuplicateNode(x)) if x==*id)); }
        assert_eq!(d.node_count(),3);
        assert_eq!(adjacency(&d),0);
    }
}

// Benchmark-only matched bitset representation; not the production IX Rust Dag.
// The exact production functions above remain the correctness reference.
fn bit(a:u64,b:u64)->u64{
    if a>=3 || b>=3 || a==b {return 0}
    let i=a*2+if b<a {b} else {b-1};
    1<<i
}
fn bit_path(mask:u64,a:u64,b:u64)->bool{
    if a==b{return true}
    if a>=3 || b>=3{return false}
    let mut reached=1<<a;
    for _ in 0..3 {
        for from in 0..3 {
            if reached&(1<<from)!=0 {
                for to in 0..3 { if mask&bit(from,to)!=0 {reached|=1<<to;} }
            }
        }
    }
    reached&(1<<b)!=0
}
fn bit_add(mask:u64,a:u64,b:u64)->(u64,u64){
    if a==b{return (1,mask)}
    if a>=3{return (2,mask)}
    if b>=3{return (3,mask)}
    if bit_path(mask,b,a){return (4,mask)}
    (0,mask|bit(a,b))
}
fn bit_topo(mask:u64,order:u64)->u64{
    let insertion=ORDERS[order as usize];
    let mut done=0;
    let mut out=0;
    for _ in 0..3 {
        let mut pick=3;
        for node in insertion.map(|n|n as u64) {
            if done&(1<<node)!=0 {continue}
            let mut blocked=false;
            for pred in 0..3 {if mask&bit(pred,node)!=0 && done&(1<<pred)==0 {blocked=true;}}
            if !blocked && pick==3 {pick=node;}
        }
        if pick==3{return 64}
        done|=1<<pick;
        out=out*4+pick;
    }
    out
}
#[test]
fn matched_bitset_benchmark_parity() {
    for [m,a,b,c,n,p] in transition_rows() {
        assert_eq!(bit_path(m,a,b),p!=0);
        assert_eq!(bit_add(m,a,b),(c,n));
    }
    for [m,o,t] in topo_rows(){assert_eq!(bit_topo(m,o),t);}
}
fn main() {
    let reps: u64=std::env::args().nth(1).unwrap_or_else(||"0".into()).parse().unwrap();
    assert!(reps<=1000);
    let trans=transition_rows();
    let top=topo_rows();
    // Convert fixture rows into same compact integer encoding as Blood, before timing.
    let trans:Vec<u64>=trans.into_iter().map(|[m,a,b,c,n,p]|m|(a<<6)|(b<<8)|(c<<10)|(n<<13)|(p<<19)).collect();
    let top:Vec<u64>=top.into_iter().map(|[m,o,t]|m|(o<<6)|(t<<9)).collect();
    let mut checksum=0;
    let start=Instant::now();
    for _ in 0..black_box(reps) {
        for &row in &trans {
            let row=black_box(row);
            let m=row&63;let a=(row>>6)&3;let b=(row>>8)&3;
            let has=bit_path(m,a,b);
            let (code,mask)=bit_add(m,a,b);
            checksum+=code*17+mask*3+u64::from(has);
        }
        for &row in &top {
            let row=black_box(row);
            checksum+=bit_topo(row&63,(row>>6)&7);
        }
    }
    let ns=start.elapsed().as_nanos();
    println!("{} {}",black_box(checksum),ns);
}
