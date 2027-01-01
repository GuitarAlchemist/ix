mod dag;
#[path="../rust/common.rs"] mod common;
use common::{outcome,Outcome,Probe};
use dag::{Dag,DagError};
struct Original(Dag<()>);
fn classify(r:Result<(),DagError>)->Outcome{
    match r{
        Ok(())=>outcome(0,"",""),
        Err(DagError::DuplicateNode(id))=>outcome(1,&id,""),
        Err(DagError::NodeNotFound(id))=>outcome(2,&id,""),
        Err(DagError::CycleDetected(a,b))=>outcome(3,&a,&b),
        Err(DagError::SelfLoop(id))=>outcome(4,&id,""),
    }
}
impl Probe for Original{
    fn new()->Self{Self(Dag::new())}
    fn add_node(&mut self,id:&str)->Outcome{classify(self.0.add_node(id,()))}
    fn add_edge(&mut self,from:&str,to:&str)->Outcome{classify(self.0.add_edge(from,to))}
    fn has_path(&self,from:&str,to:&str)->bool{self.0.has_path(from,to)}
    fn node_count(&self)->usize{self.0.node_count()}
    fn edge_count(&self)->usize{self.0.edge_count()}
    fn node_ids(&self)->Vec<String>{self.0.node_ids().to_vec()}
    fn topological_sort(&self)->Vec<String>{self.0.topological_sort().into_iter().cloned().collect()}
    fn edge_snapshot(&self)->Vec<(String,String)>{
        let mut out=vec![];
        for a in self.0.node_ids(){for b in self.0.node_ids(){
            let forward=self.0.successors(a).iter().any(|&s|s==b);
            let reverse=self.0.predecessors(b).iter().any(|&s|s==a);
            assert_eq!(forward,reverse);
            if forward{out.push((a.clone(),b.clone()));}
        }}
        assert_eq!(out.len(),self.0.edge_count());
        out
    }
}
include!("../rust/generated_fixture.rs");
#[test]
fn actual_original_dynamic_operation_corpus(){generated::<Original>();}
