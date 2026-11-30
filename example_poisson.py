# The first Poisson problem:  -Delta u = f in (0,1)^2,  u = 0 on the boundary.
# Run with:  python example_poisson.py
import numpy as np
from femsolver import *

uex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
f = lambda x, y: 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def Solve(mesh):
    V = H1(mesh, order=1, dirichlet=".*")
    a = Laplace(V)
    a.Assemble()
    b = Source(V, f)
    b.Assemble()
    gfu = GridFunction(V)
    free = V.FreeDofs
    gfu.vec[free] = np.linalg.solve(a.mat[np.ix_(free, free)], b.vec[free])
    return gfu


def L2Error(gfu, uex, order=4):
    # the integrand gets the element number nr, so gfu.Evaluate needs no element search
    mesh = gfu.space.mesh
    err2 = Integrate(lambda x, y, nr: (gfu.Evaluate(x, y, nr) - uex(x, y))**2,
                     mesh, order=order, element=True)
    return np.sqrt(err2)


if __name__ == "__main__":
    print("    n   ndof   max nodal error   L2 error")
    for n in [4, 8, 16, 32]:
        mesh = MakeStructuredMesh(n, n)
        gfu = Solve(mesh)
        p = mesh.points
        nodal = np.max(np.abs(gfu.vec - uex(p[:, 0], p[:, 1])))
        print(f"{n:5d} {mesh.nv:6d}   {nodal:.3e}         {L2Error(gfu, uex):.3e}")
    Draw(Solve(MakeStructuredMesh(16, 16)), surface=True)
