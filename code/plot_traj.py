import numpy as np, matplotlib.pyplot as plt, sys
d = np.loadtxt(sys.argv[1])                    # t tx ty tz qx qy qz qw
x, z = d[:, 1], d[:, 3]
plt.figure(figsize=(7, 7))
plt.plot(x, z, '-o', ms=2)
plt.plot(x[0], z[0], 'go', ms=10, label='start')
plt.plot(x[-1], z[-1], 'ro', ms=10, label='end')
plt.axis('equal'); plt.legend()
plt.title(f"Camera path from above ({len(d)} keyframes, unknown scale)")
plt.xlabel('x'); plt.ylabel('z')
plt.savefig(sys.argv[1].replace('.txt', '.png'), dpi=120)
plt.show()
