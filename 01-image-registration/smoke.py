import numpy as np
from mutual_information import calcola_mutua_informazione as mi

x = np.array([[0, 255], [0, 255]], dtype=np.uint8)
assert np.isclose(mi(x, x, 2), np.log(2))
assert np.isclose(mi(x, x.T, 2), 0)
try:
    mi(x, x, 2, mask=np.zeros_like(x))
except ValueError:
    pass
else:
    raise AssertionError("Maschera vuota accettata")
print("OK: mutua informazione e maschera")
