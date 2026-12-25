import unittest,importlib.util
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location("diffusion",Path(__file__).parent/"Code/Social Dynamics/PDE Model for diffusion.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
    def test_mass_and_bounds(self):
        A=np.array([[0,1,0],[1,0,1],[0,1,0]])
        h=m.simulate(A,[1,0,0],dt=.1,reaction_rate=0)
        np.testing.assert_allclose(h.sum(axis=1),1)
        self.assertTrue(np.all((h>=0)&(h<=1)))
        g=m.simulate(A,[1,0,0],dt=.1,reaction_rate=.5)
        self.assertTrue(np.all((g>=0)&(g<=1)))
        self.assertTrue(np.all(np.diff(g.sum(axis=1))>=-1e-12))
    def test_reject_unstable(self):
        with self.assertRaises(ValueError):
            m.simulate([[0,1],[1,0]],[1,0],dt=10)
