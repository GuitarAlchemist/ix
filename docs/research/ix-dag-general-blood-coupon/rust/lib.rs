mod common;
mod matched;
pub use common::{outcome,Outcome,Probe};
pub use matched::Graph;
#[cfg(test)]
mod tests {
    use super::*;
    include!("generated_fixture.rs");
    #[test]
    fn generated_dynamic_dag_operation_corpus(){generated::<Graph>();}
    #[test]
    fn utf8_exact_ids_error_payload_and_insertion_order(){
        let mut g=Graph::new();
        for id in ["","é","é","α","𐍈","É"]{assert_eq!(g.add_node(id),outcome(0,"",""));}
        assert_eq!(g.add_node("é"),outcome(1,"é",""));
        assert_eq!(g.node_count(),6);
        assert!(g.has_path("absent","absent"));
        assert!(!g.has_path("absent","é"));
        assert_eq!(g.add_edge("absent","absent"),outcome(4,"absent",""));
        assert_eq!(g.add_edge("missing-a","missing-b"),outcome(2,"missing-a",""));
        assert_eq!(g.add_edge("α","missing-b"),outcome(2,"missing-b",""));
        assert_eq!(g.add_edge("α","é"),outcome(0,"",""));
        assert_eq!(g.add_edge("α","é"),outcome(0,"",""));
        assert_eq!(g.edge_count(),1);
        assert_eq!(g.add_edge("é","α"),outcome(3,"é","α"));
        assert_eq!(g.edge_count(),1);
        assert_eq!(g.topological_sort(),["","é","α","é","𐍈","É"]);
    }
    #[test]
    fn dynamic_chain_crosses_fixed_bitset_capacity(){
        let mut g=Graph::new();
        for i in 0..130{assert_eq!(g.add_node(&format!("node-{i}")),outcome(0,"",""));}
        for i in 0..129{assert_eq!(g.add_edge(&format!("node-{i}"),&format!("node-{}",i+1)),outcome(0,"",""));}
        assert_eq!(g.node_count(),130);assert_eq!(g.edge_count(),129);
        assert!(g.has_path("node-0","node-129"));assert!(!g.has_path("node-129","node-0"));
        assert_eq!(g.add_edge("node-129","node-0"),outcome(3,"node-129","node-0"));
        assert_eq!(g.edge_count(),129);
        assert_eq!(g.topological_sort(),(0..130).map(|i|format!("node-{i}")).collect::<Vec<_>>());
    }
}
