# Tests of the load vector b_i = int f phi_i and of Integrate(..., element=True).
# Run with:  python example_source.py
import numpy as np
from femsolver import *

# f = 1 on MakeStructuredMesh(1, 1): b_i = sum of |T|/3 over the elements at vertex i
mesh = MakeStructuredMesh(1, 1)
V = H1(mesh)
b = Source(V, lambda x, y: 1 + 0 * x)
b.Assemble()
print("f = 1, 1x1 mesh:", b.vec)

# a linear function is interpolated exactly: int u_h = 1/2 and ||u - u_h|| = 0
mesh = MakeStructuredMesh(4, 4)
gfu = GridFunction(H1(mesh))
ulin = lambda x, y: 1 + 2 * x - 3 * y
gfu.Set(ulin)
print("int u_h =", Integrate(lambda x, y, nr: gfu.Evaluate(x, y, nr), mesh, order=1, element=True))
print("||u - u_h|| =", np.sqrt(abs(Integrate(lambda x, y, nr: (gfu.Evaluate(x, y, nr) - ulin(x, y))**2,
                                             mesh, order=2, element=True))))

f = lambda x, y: x * y
uex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

print("    n   sum(b) - int f   b.u - int f u_h   L2 interpolation error")
for n in [4, 8, 16, 32]:
    mesh = MakeStructuredMesh(n, n)
    V = H1(mesh)
    b = Source(V, f)
    b.Assemble()
    gfu = GridFunction(V)
    gfu.Set(uex)
    # sum_i phi_i = 1  =>  sum_i b_i = int f = 1/4
    test1 = np.sum(b.vec) - Integrate(f, mesh, order=3)
    # b . u = sum_i u_i int f phi_i = int f u_h
    fuh = Integrate(lambda x, y, nr: f(x, y) * gfu.Evaluate(x, y, nr), mesh, order=3, element=True)
    test2 = b.vec @ gfu.vec - fuh
    err = np.sqrt(Integrate(lambda x, y, nr: (gfu.Evaluate(x, y, nr) - uex(x, y))**2,
                            mesh, order=4, element=True))
    print(f"{n:5d}   {test1:.1e}          {test2:.1e}           {err:.3e}")
