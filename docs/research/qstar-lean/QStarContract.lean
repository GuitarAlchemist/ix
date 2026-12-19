import Std

namespace IX.QStar

def pathCost : List Nat → Nat
  | [] => 0
  | w :: ws => w + pathCost ws

private theorem pathCost_append (xs ys : List Nat) :
    pathCost (xs ++ ys) = pathCost xs + pathCost ys := by
  induction xs with
  | nil => simp [pathCost]
  | cons w ws ih => simp [pathCost, ih, Nat.add_assoc]

-- Keep the cost and the exact version of its path together in a queue entry.
structure Entry where
  edgeCosts : List Nat
  g : Nat
  agrees : g = pathCost edgeCosts

def start : Entry := ⟨[], 0, rfl⟩

def extend (e : Entry) (w : Nat) : Entry :=
  ⟨e.edgeCosts ++ [w], e.g + w, by
    rw [pathCost_append, e.agrees]
    simp [pathCost]⟩

def follow (e : Entry) (ws : List Nat) : Entry :=
  ws.foldl extend e

theorem every_extension_preserves_cost (e : Entry) (ws : List Nat) :
    (follow e ws).g = pathCost (follow e ws).edgeCosts :=
  (follow e ws).agrees

-- This is the algebraic termination lemma, NOT a proof that IX's queue
-- maintains the required frontier witness or pops the least valid priority.
theorem goal_bound_from_frontier
    (weight prefixCost remaining optimum h goalCost : Nat)
    (hw : 1 ≤ weight)
    (optimalPrefix : prefixCost + remaining = optimum)
    (admissible : h ≤ remaining)
    (minimumGoal : goalCost ≤ prefixCost + weight * h) :
    goalCost ≤ weight * optimum := by
  have hp : prefixCost ≤ weight * prefixCost := by
    simpa using Nat.mul_le_mul_right prefixCost hw
  have hr := Nat.mul_le_mul_left weight admissible
  rw [← optimalPrefix, Nat.mul_add]
  omega

-- The two Rust fixtures, encoded as their returned and optimal edge costs.
theorem four_node_receipt_is_inconsistent :
    (6 : Nat) ≠ pathCost [1, 1, 3] := by decide

theorem five_node_consistent_receipt_can_be_suboptimal :
    pathCost [1, 1, 1, 3] < pathCost [4, 3] := by decide

#print axioms every_extension_preserves_cost
#print axioms goal_bound_from_frontier
#print axioms four_node_receipt_is_inconsistent
#print axioms five_node_consistent_receipt_can_be_suboptimal
end IX.QStar
