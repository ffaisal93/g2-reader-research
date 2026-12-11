import numpy as np

class AcceptanceProbability:
    """Unconditional probability mass on the fully-correct choice."""
    def predict(self,x):return np.asarray(x)[:,0]*np.asarray(x)[:,1]
