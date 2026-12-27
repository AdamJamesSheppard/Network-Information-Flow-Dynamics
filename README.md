# Information flow on networks

This repository explores information propagation using dynamical systems, graph signal processing and agent-based models. The individual simulations are exploratory and do not establish predictive accuracy for real social networks or collective behaviour.

## A mathematical reference: diffusion on a graph

Let $A$ be the symmetric nonnegative adjacency matrix of an undirected graph, $D=\operatorname{diag}(A\mathbf 1)$ its degree matrix, and $L=D-A$ its Laplacian. For node values $u_i\in[0,1]$, a simple continuous-time model is

$$\dot u=-\kappa Lu+r\,u\odot(1-u).$$

Diffusion moves values from high to low neighbours. If $r=0$, symmetry implies $\mathbf 1^T L=0$, so total node state is conserved. For $r>0$ the reaction term can increase the total state. These are mathematical model properties; they need not hold for real information transmission.

The revised Euler update uses an explicit timestep and enforces $\Delta t(\kappa d_{\max}+r)\leq1$. This is sufficient for the update to preserve the interval $[0,1]$: the diffusion contribution is a weighted combination of neighbouring states, and the remaining logistic increment cannot exceed the remaining distance to one under this bound. The earlier script clipped overshoots, concealing the consequences of an unsuitable step size.

![Graph diffusion and reaction on two connected rings](diffusion_example.svg)

Both panels use the same graph and initial state. The bridge permits spread between rings. The two models differ only in the reaction rate.

```bash
python "Code/Social Dynamics/PDE Model for diffusion.py"
python -m unittest test_graph_diffusion.py
```

Other historical models, animations and PDFs are retained. Agent-based, Kalman and neural experiments should be regarded as separate hypotheses, with calibration, held-out evaluation and identifiability checks still required.

## Mathematical textbook introduction

[Read the mathematical introduction (PDF)](docs/Textbook-Introduction.pdf) · [LaTeX source](docs/Textbook-Introduction.tex).

The companion develops the mathematical foundations, worked examples, figures, implementation changes and limitations.

[Open the worked Python tutorial](Tutorial.ipynb) in Jupyter from the repository root. Run the cells in order to reproduce the figure, investigate the assumptions and run the regression tests.
