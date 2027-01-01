// Matched dynamic representation for developer-loop measurement only, not original IX.
use crate::common::{outcome,Outcome,Probe};
#[derive(Clone,Copy,PartialEq,Eq)]
struct Edge { from:usize,to:usize }
pub struct Graph { ids:Vec<String>,edges:Vec<Edge> }
impl Graph {
    fn index(&self,id:&str)->Option<usize>{self.ids.iter().position(|x|x==id)}
    fn path_idx(&self,a:usize,b:usize)->bool{
        if a==b{return true}
        let mut visited=vec![false;self.ids.len()];
        let mut queue=vec![a];
        visited[a]=true;
        let mut at=0;
        while at<queue.len(){
            let current=queue[at];
            for e in &self.edges{
                if e.from==current{
                    if e.to==b{return true}
                    if !visited[e.to]{visited[e.to]=true;queue.push(e.to);}
                }
            }
            at+=1;
        }
        false
    }
}
impl Probe for Graph{
    fn new()->Self {Self{ids:vec![],edges:vec![]}}
    fn add_node(&mut self,id:&str)->Outcome{
        if self.index(id).is_some(){return outcome(1,id,"")}
        self.ids.push(id.into());outcome(0,"","")
    }
    fn add_edge(&mut self,from:&str,to:&str)->Outcome{
        if from==to{return outcome(4,from,"")}
        let Some(a)=self.index(from) else{return outcome(2,from,"")};
        let Some(b)=self.index(to) else{return outcome(2,to,"")};
        if self.path_idx(b,a){return outcome(3,from,to)}
        let e=Edge{from:a,to:b};
        if !self.edges.contains(&e){self.edges.push(e)}
        outcome(0,"","")
    }
    fn has_path(&self,from:&str,to:&str)->bool{
        if from==to{return true}
        let Some(a)=self.index(from) else{return false};
        let Some(b)=self.index(to) else{return false};
        self.path_idx(a,b)
    }
    fn node_count(&self)->usize{self.ids.len()}
    fn edge_count(&self)->usize{self.edges.len()}
    fn node_ids(&self)->Vec<String>{self.ids.clone()}
    fn edge_snapshot(&self)->Vec<(String,String)>{
        let mut out=vec![];
        for from in 0..self.ids.len(){for to in 0..self.ids.len(){
            if self.edges.contains(&Edge{from,to}){out.push((self.ids[from].clone(),self.ids[to].clone()));}
        }}
        out
    }
    fn topological_sort(&self)->Vec<String>{
        let n=self.ids.len();
        let mut indegree=vec![0usize;n];
        let mut done=vec![false;n];
        let mut sorted=vec![];
        for e in &self.edges{indegree[e.to]+=1;}
        for _ in 0..n{
            let mut pick=n;
            for i in 0..n{if !done[i]&&indegree[i]==0&&pick==n{pick=i;}}
            if pick==n{return sorted}
            done[pick]=true;
            sorted.push(self.ids[pick].clone());
            for e in &self.edges{if e.from==pick{indegree[e.to]-=1;}}
        }
        sorted
    }
}
