# Convergence in the L2 norm and the H1 seminorm for -Delta u = f, u = u_D:
#   1) u = sin(pi x) sin(pi y) on the unit square (smooth solution),
#   2) u = r^(2/3) sin(2 phi / 3) on an L-shaped domain (corner singularity).
# Run with:  python example_convergence.py
import numpy as np
import matplotlib.pyplot as plt
from netgen.occ import WorkPlane, OCCGeometry
from femsolver import *
from example_poisson import L2Error
from example_dirichlet import Solve          # Solve(mesh, f, uD, dirichlet)


def H1Error(gfu, dux, duy, order=4):
    """|u - u_h|_{H^1} for the exact gradient (dux, duy) of u."""
    def integrand(x, y, nr):
        ux, uy = gfu.DEvaluate(x, y, nr)
        return (dux(x, y) - ux)**2 + (duy(x, y) - uy)**2
    mesh = gfu.space.mesh
    return np.sqrt(Integrate(integrand, mesh, order=order, element=True))


def Study(name, meshes, h, f, uex, dux, duy):
    """Errors on meshes with mesh sizes h; prints them with the EOC."""
    l2, h1 = [], []
    for mesh in meshes:
        gfu = Solve(mesh, f, uex, ".*")
        l2.append(L2Error(gfu, uex))
        h1.append(H1Error(gfu, dux, duy))
    l2, h1 = np.array(l2), np.array(h1)
    eoc = lambda e: np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
    eoc2, eoc1 = eoc(l2), eoc(h1)
    print(f"{name}\n       h   ndof  L2 error    eoc  H1 error    eoc")
    for k, mesh in enumerate(meshes):
        p2 = f"{eoc2[k-1]:5.2f}" if k else "     "
        p1 = f"{eoc1[k-1]:5.2f}" if k else ""
        print(f"{h[k]:8.4f}{mesh.nv:7d}  {l2[k]:.3e} {p2}  {h1[k]:.3e} {p1}")
    return l2, h1


# 1) unit square, MakeStructuredMesh(n, n) with h = 1/n
uS = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
fS = lambda x, y: 2 * np.pi**2 * uS(x, y)
duxS = lambda x, y: np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
duyS = lambda x, y: np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
ns = [4, 8, 16, 32, 64]
hS = 1 / np.array(ns)

# 2) L-shape (-1,1)^2 without (0,1)x(-1,0), angle 3 pi / 2 at the origin
phi = lambda x, y: np.mod(np.arctan2(y, x), 2 * np.pi)      # in [0, 2 pi)
r = lambda x, y: np.sqrt(x**2 + y**2)
uL = lambda x, y: r(x, y)**(2/3) * np.sin(2/3 * phi(x, y))
fL = lambda x, y: 0 * x
duxL = lambda x, y: -2/3 * r(x, y)**(-1/3) * np.sin(phi(x, y) / 3)
duyL = lambda x, y: 2/3 * r(x, y)**(-1/3) * np.cos(phi(x, y) / 3)


def LShapeMeshes(levels=5, maxh=0.5):
    """Coarse NGSolve mesh, refined uniformly: h is halved on every level."""
    shape = (WorkPlane().MoveTo(-1, -1).LineTo(0, -1).LineTo(0, 0)
             .LineTo(1, 0).LineTo(1, 1).LineTo(-1, 1).Close().Face())
    ngmesh = OCCGeometry(shape, dim=2).GenerateMesh(maxh=maxh)
    meshes = []
    for level in range(levels):
        meshes.append(Mesh(ngmesh))
        ngmesh.Refine()
    return meshes, maxh / 2**np.arange(levels)


def PlotConvergence(ax, h, l2, h1, title):
    ax.loglog(h, l2, "o-", label=r"$\|u - u_h\|_{L^2}$")
    ax.loglog(h, h1, "s-", label=r"$|u - u_h|_{H^1}$")
    # reference lines (the constants only shift them)
    ax.loglog(h, h, "k--", label="$h$")
    ax.loglog(h, h**2 / 4, "k:", label="$h^2/4$")
    ax.set_xlabel("$h$")
    ax.set_title(title)
    ax.legend()


if __name__ == "__main__":
    l2S, h1S = Study("unit square", [MakeStructuredMesh(n, n) for n in ns],
                     hS, fS, uS, duxS, duyS)
    meshesL, hL = LShapeMeshes()
    l2L, h1L = Study("L-shape", meshesL, hL, fL, uL, duxL, duyL)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    PlotConvergence(ax1, hS, l2S, h1S, "unit square")
    PlotConvergence(ax2, hL, l2L, h1L, "L-shape")
    plt.show()
