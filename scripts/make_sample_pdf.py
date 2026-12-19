"""Create data/sample/optimization_notes.pdf: short study notes written for this repo.

The text is original and released under CC0 (public domain), so the PDF can be
shared freely. Run:  uv run python scripts/make_sample_pdf.py
"""

from pathlib import Path

from fpdf import FPDF

PAGES = {
    "1. Linear programming": (
        "A linear program (LP) optimizes a linear objective function subject to linear "
        "equality and inequality constraints. The set of points that satisfy all constraints "
        "is called the feasible region. For a linear program the feasible region is a convex "
        "polyhedron. If an optimal solution exists and the feasible region has a vertex, then "
        "at least one optimal solution lies at a vertex (corner point) of the polyhedron. "
        "A problem is infeasible when no point satisfies all constraints, and unbounded when "
        "the objective can be improved forever. The standard form of an LP is: minimize c^T x "
        "subject to Ax = b and x >= 0. Inequalities are turned into equalities by adding "
        "slack variables, one per constraint. Free variables are written as the difference "
        "of two non-negative variables."
    ),
    "2. The simplex method": (
        "The simplex method, published by George Dantzig in 1947, walks from one vertex of "
        "the feasible region to a neighbouring vertex with a better objective value. Each "
        "vertex corresponds to a basic feasible solution, defined by a set of basic variables. "
        "In every iteration one non-basic variable enters the basis and one basic variable "
        "leaves it; this exchange is called a pivot. The entering variable is chosen by its "
        "reduced cost: in a minimization problem a negative reduced cost means the objective "
        "can still decrease. The leaving variable is found with the minimum ratio test, which "
        "keeps the next solution feasible. When no reduced cost is negative, the current basic "
        "feasible solution is optimal. Degenerate pivots can cause cycling; Bland's rule, "
        "which always picks the lowest index, prevents cycling. If no starting basis is known, "
        "a Phase I problem with artificial variables finds one."
    ),
    "3. Duality": (
        "Every linear program, called the primal, has a dual linear program. A primal "
        "constraint becomes a dual variable and a primal variable becomes a dual constraint. "
        "Weak duality says that the objective value of any feasible dual solution is a bound "
        "on the primal objective value. Strong duality says that if the primal has an optimal "
        "solution, then the dual also has one and both optimal objective values are equal. "
        "Complementary slackness links the two optimal solutions: if a dual variable is "
        "positive, the matching primal constraint is tight, and if a primal constraint has "
        "slack, the matching dual variable is zero. Optimal dual variables are also called "
        "shadow prices: a shadow price tells how much the optimal objective changes when the "
        "right-hand side of a constraint increases by one unit."
    ),
    "4. Integer programming": (
        "An integer program requires some or all variables to take whole-number values. "
        "Binary variables, which can only be 0 or 1, model yes-or-no decisions such as "
        "opening a warehouse. Dropping the integer requirement gives the LP relaxation, whose "
        "optimal value is a bound on the integer optimum. Branch and bound solves integer "
        "programs by splitting the problem on a fractional variable into two subproblems and "
        "pruning every subproblem whose relaxation bound is worse than the best integer "
        "solution found so far, called the incumbent. Cutting planes are extra inequalities "
        "that remove fractional points without removing any integer solution. Gomory cuts "
        "are a classic family of cutting planes. The gap between the best bound and the "
        "incumbent is called the optimality gap."
    ),
    "5. Gradient descent and convexity": (
        "A function is convex if the straight line between any two points on its graph lies "
        "on or above the graph. For a convex function every local minimum is a global minimum, "
        "which makes convex problems much easier to solve. Gradient descent minimizes a "
        "differentiable function by repeatedly taking a step in the direction of the negative "
        "gradient. The step size is called the learning rate. A learning rate that is too "
        "large makes the iterates diverge, while a very small learning rate makes progress "
        "slow. Stochastic gradient descent estimates the gradient from a small random batch "
        "of data instead of the full data set, which makes each step much cheaper. "
        "Newton's method uses the Hessian matrix of second derivatives and converges "
        "quadratically near the minimum, but each step is expensive for many variables."
    ),
    "6. Constraints and multipliers": (
        "For problems with equality constraints, the method of Lagrange multipliers adds each "
        "constraint to the objective with a multiplier and looks for points where the gradient "
        "of this Lagrangian is zero. The Karush-Kuhn-Tucker (KKT) conditions extend this idea "
        "to inequality constraints. The KKT conditions are stationarity, primal feasibility, "
        "dual feasibility (multipliers of inequality constraints are non-negative) and "
        "complementary slackness. For convex problems that satisfy a constraint qualification "
        "such as Slater's condition, the KKT conditions are both necessary and sufficient for "
        "optimality. Penalty methods take another route: they remove the constraints and add a "
        "term to the objective that grows when a constraint is violated."
    ),
}


def main() -> None:
    """Write one section per page into the sample PDF."""
    pdf = FPDF()
    pdf.set_title("Open study notes: optimization basics (CC0)")
    for heading, body in PAGES.items():
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
    out = Path(__file__).resolve().parents[1] / "data" / "sample" / "optimization_notes.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
