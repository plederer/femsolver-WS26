# Inhomogeneous Dirichlet conditions by homogenization:
#   -Delta u = f in (0,1)^2,  u = u_D on Gamma_D,  grad u.n = 0 elsewhere
# Run with:  python example_dirichlet.py
import numpy as np
import matplotlib.pyplot as plt
from femsolver import *
from example_poisson import L2Error


def Solve(mesh, f, uD, dirichlet):
    V = H1(mesh, order=1, dirichlet=dirichlet)
    a = Laplace(V)
    a.Assemble()
    b = Source(V, f)
    b.Assemble()
    gfu = GridFunction(V)
    gfu.SetBoundary(uD, dirichlet)      # x^D (zero at the free dofs)
    r = b.vec - a.mat @ gfu.vec         # homogenization: b - A x^D
    free = V.FreeDofs
    gfu.vec[free] = np.linalg.solve(a.mat[np.ix_(free, free)], r[free])
    return gfu


# u = cos(pi x) cos(pi y): grad u.n = 0 at the bottom and the top
uex = lambda x, y: np.cos(np.pi * x) * np.cos(np.pi * y)
f = lambda x, y: 2 * np.pi**2 * np.cos(np.pi * x) * np.cos(np.pi * y)


def ConvergenceStudy(dirichlet, ns=(4, 8, 16, 32, 64)):
    """Mesh sizes h = 1/n and L2 errors; prints them with the EOC."""
    h = 1 / np.array(ns)
    err = []
    for n in ns:
        gfu = Solve(MakeStructuredMesh(n, n), f, uex, dirichlet)
        err.append(L2Error(gfu, uex))
    err = np.array(err)
    # e = C h^p on two meshes:  p = log(e_1 / e_2) / log(h_1 / h_2)
    eoc = np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])
    print(f"dirichlet = {dirichlet!r}\n    n   L2 error    eoc")
    for k, n in enumerate(ns):
        print(f"{n:5d}   {err[k]:.3e}" + (f"  {eoc[k-1]:.2f}" if k else ""))
    return h, err


def PlotConvergence(ax):
    for dirichlet in ["left|right", ".*"]:
        h, err = ConvergenceStudy(dirichlet)
        ax.loglog(h, err, "o-", label=f"dirichlet={dirichlet!r}")
    # reference lines with slope 1 and 2 (the constants only shift them)
    ax.loglog(h, h, "k--", label="$h$")
    ax.loglog(h, h**2 / 4, "k:", label="$h^2/4$")
    ax.set_xlabel("$h$")
    ax.set_ylabel(r"$\|u - u_h\|_{L^2}$")
    ax.legend()


if __name__ == "__main__":
    fig, ax = plt.subplots()
    PlotConvergence(ax)
    plt.show()
