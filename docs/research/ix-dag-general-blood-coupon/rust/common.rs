pub type Outcome = (u64,String,String);
pub fn outcome(code:u64,a:&str,b:&str)->Outcome { (code,a.into(),b.into()) }
pub trait Probe {
    fn new()->Self;
    fn add_node(&mut self,id:&str)->Outcome;
    fn add_edge(&mut self,from:&str,to:&str)->Outcome;
    fn has_path(&self,from:&str,to:&str)->bool;
    fn node_count(&self)->usize;
    fn edge_count(&self)->usize;
    fn node_ids(&self)->Vec<String>;
    fn topological_sort(&self)->Vec<String>;
    fn edge_snapshot(&self)->Vec<(String,String)>;
}
