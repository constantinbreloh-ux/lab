# Prüft, ob alles installiert ist: Rolling Mean dreimal gebaut, alle müssen gleich sein.
import numpy as np, pandas as pd, torch

x = np.random.randn(10_000).cumsum()
w = 20
loop = np.array([x[i-w+1:i+1].mean() for i in range(w-1, len(x))])
c = np.cumsum(np.insert(x, 0, 0.0))
fast = (c[w:] - c[:-w]) / w
pand = pd.Series(x).rolling(w).mean().dropna().to_numpy()
tor = torch.tensor(x).unfold(0, w, 1).mean(dim=1).numpy()

for name, r in [("cumsum", fast), ("pandas", pand), ("torch", tor)]:
    np.testing.assert_allclose(loop, r, rtol=1e-9, atol=1e-9)
print(f"OK – numpy {np.__version__}, pandas {pd.__version__}, torch {torch.__version__}")
